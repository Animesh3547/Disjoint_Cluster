"""Resolve, download, and verify 8 related speech-codec reference PDFs into literature/pdfs/.

Multi-source open-access resolution order per paper (1.5 s polite rate limit):
  1. arXiv API (export.arxiv.org/api/query -> arxiv.org/pdf/<id>.pdf)
  2. OpenAlex API & Semantic Scholar Graph API (openAccessPdf / ArXiv / DOI / OA PDF links)
  3. Venue archives directly (OpenReview API, ISCA Archive, AAAI OJS)

Strict post-download verification:
  - Starts with %PDF- magic bytes and size > 50 KB
  - Valid pypdf.PdfReader with >= 2 pages
  - Page-1/2 keyword verification (rejects and deletes mismatched/HTML/error payloads)
  - Blocked/unavailable papers are honestly logged as "manual_download_required" with exact URLs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
LIT_DIR = ROOT_DIR / "literature"
PDF_DIR = LIT_DIR / "pdfs"
MANIFEST_JSON_PATH = LIT_DIR / "manifest.json"
MANIFEST_MD_PATH = LIT_DIR / "MANIFEST.md"

USER_AGENT = "DisjointClusterResearchAudit/1.0 (https://github.com/Animesh3547/Disjoint_Cluster)"
REQUEST_TIMEOUT_SEC = 25
RATE_LIMIT_SEC = 1.5


@dataclass(frozen=True)
class PaperSpec:
    filename: str
    short_name: str
    target_paper: str
    venue_year: str
    priority_note: str
    arxiv_queries: tuple[str, ...]
    search_queries: tuple[str, ...]
    # List of OR-groups that MUST ALL match on Pages 1-2 (each group has synonymous/required substrings)
    keyword_groups: tuple[tuple[str, ...], ...]
    venue_hint: str
    fallback_search_url: str


PAPER_SPECS: tuple[PaperSpec, ...] = (
    PaperSpec(
        filename="01_SpeechTokenizer_ICLR2024.pdf",
        short_name="SpeechTokenizer",
        target_paper="SpeechTokenizer: Unified Speech Tokenizer for Speech Language Models",
        venue_year="ICLR 2024",
        priority_note="Hierarchical RVQ semantic-acoustic disentanglement",
        arxiv_queries=('ti:"SpeechTokenizer"', 'all:"SpeechTokenizer" AND all:"semantic"'),
        search_queries=("SpeechTokenizer Unified Speech Tokenizer for Speech Language Models",),
        keyword_groups=(("speechtokenizer",), ("rvq", "semantic")),
        venue_hint="openreview",
        fallback_search_url="https://openreview.net/search?term=SpeechTokenizer",
    ),
    PaperSpec(
        filename="02_FACodec_NaturalSpeech3_2024.pdf",
        short_name="NaturalSpeech 3 / FACodec",
        target_paper="NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models",
        venue_year="ICML / arXiv 2024",
        priority_note="Factorized content/prosody/timbre codec",
        arxiv_queries=('ti:"NaturalSpeech 3"', 'all:"FACodec" AND all:"NaturalSpeech"'),
        search_queries=("NaturalSpeech 3 Zero-Shot Speech Synthesis with Factorized Codec", "FACodec Speech Synthesis"),
        keyword_groups=(("facodec", "naturalspeech 3"), ("prosody",)),
        venue_hint="icml",
        fallback_search_url="https://arxiv.org/search/?query=NaturalSpeech+3+FACodec&searchtype=all",
    ),
    PaperSpec(
        filename="03_Hierarchical_Audio_Codec_2025.pdf",
        short_name="Hierarchical Audio Codec",
        target_paper="Hierarchical Audio Codec (factorizing acoustic, phonetic, and lexical information)",
        venue_year="arXiv 2025",
        priority_note="Acoustic / phonetic / lexical hierarchy",
        arxiv_queries=(
            'all:"Hierarchical" AND all:"phonetic" AND all:"lexical" AND all:"codec"',
            'ti:"Hierarchical Audio Codec"',
        ),
        search_queries=(
            "Hierarchical Audio Codec factorizing acoustic phonetic lexical",
            "Hierarchical phonetic lexical speech codec",
        ),
        keyword_groups=(("hierarchical",), ("phonetic",), ("lexical",)),
        venue_hint="arxiv",
        fallback_search_url="https://arxiv.org/search/?query=Hierarchical+Audio+Codec+phonetic+lexical&searchtype=all",
    ),
    PaperSpec(
        filename="04_SACodec_AAAI2026.pdf",
        short_name="SACodec",
        target_paper="SACodec (semantic anchoring + second quantizer for acoustic residuals)",
        venue_year="AAAI 2026",
        priority_note="Semantic anchoring + residual quantizer",
        arxiv_queries=('all:"SACodec"', 'all:"SACodec" AND all:"semantic"'),
        search_queries=("SACodec semantic anchoring acoustic", "SACodec speech"),
        keyword_groups=(("sacodec",), ("semantic",)),
        venue_hint="aaai",
        fallback_search_url="https://ojs.aaai.org/index.php/AAAI/search/search?query=SACodec",
    ),
    PaperSpec(
        filename="05_LSCodec_Interspeech2025.pdf",
        short_name="LSCodec",
        target_paper="LSCodec: Low-Bitrate and Speaker-Decoupled Discrete Speech Codec",
        venue_year="Interspeech 2025",
        priority_note="Low-bitrate speaker-decoupled (0.25 kbps at 25 Hz)",
        arxiv_queries=('all:"LSCodec"', 'ti:"LSCodec"'),
        search_queries=("LSCodec Low-Bitrate Speaker-Decoupled Speech Codec", "LSCodec"),
        keyword_groups=(("lscodec",), ("speaker",)),
        venue_hint="isca2025",
        fallback_search_url="https://www.isca-archive.org/index.html",
    ),
    PaperSpec(
        filename="06_SDP-Codec_Interspeech2026.pdf",
        short_name="SDP-Codec",
        target_paper="SDP-Codec (global speaker branch, local content tokens, separate pitch pathway)",
        venue_year="Interspeech 2026",
        priority_note="Priority: Closest Stage 2 overlap",
        arxiv_queries=('all:"SDP-Codec"', 'all:"SDP-Codec" AND all:"speech"'),
        search_queries=("SDP-Codec speaker content pitch", "SDP-Codec"),
        keyword_groups=(("sdp-codec",), ("pitch", "speaker")),
        venue_hint="isca2026",
        fallback_search_url="https://www.isca-archive.org/index.html",
    ),
    PaperSpec(
        filename="07_MSR-Codec_Interspeech2026.pdf",
        short_name="MSR-Codec",
        target_paper="MSR-Codec (separate semantic, timbre, prosody, and residual streams)",
        venue_year="Interspeech 2026",
        priority_note="Multi-stream semantic/timbre/prosody",
        arxiv_queries=('all:"MSR-Codec"', 'all:"MSR-Codec" AND all:"speech"'),
        search_queries=("MSR-Codec semantic timbre prosody", "MSR-Codec"),
        keyword_groups=(("msr-codec",), ("prosody", "timbre")),
        venue_hint="isca2026",
        fallback_search_url="https://www.isca-archive.org/index.html",
    ),
    PaperSpec(
        filename="08_ContextCodec_Interspeech2026.pdf",
        short_name="ContextCodec",
        target_paper="ContextCodec (separates content-focused context from acoustic details, ~500 bps)",
        venue_year="Interspeech 2026",
        priority_note="Content context vs. acoustic details (~500 bps)",
        arxiv_queries=('all:"ContextCodec"', 'ti:"ContextCodec"'),
        search_queries=("ContextCodec speech 500 bps", "ContextCodec"),
        keyword_groups=(("contextcodec",), ("500", "context")),
        venue_hint="isca2026",
        fallback_search_url="https://www.isca-archive.org/index.html",
    ),
)


class PoliteClient:
    """HTTP session wrapper enforcing User-Agent and >= 1.5 s between external queries."""

    def __init__(self, delay_sec: float = RATE_LIMIT_SEC) -> None:
        self.delay_sec = delay_sec
        self._last_req = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def get(self, url: str, params: dict[str, Any] | None = None, stream: bool = False) -> requests.Response | None:
        elapsed = time.time() - self._last_req
        if elapsed < self.delay_sec:
            time.sleep(self.delay_sec - elapsed)
        try:
            resp = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT_SEC, stream=stream, allow_redirects=True)
            self._last_req = time.time()
            return resp
        except requests.RequestException as exc:
            self._last_req = time.time()
            print(f"    [net-err] {url} -> {exc}", flush=True)
            return None


def _normalize_text(txt: str) -> str:
    txt = txt.replace("-\n", "").replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", txt).strip().lower()


def _check_keywords(text_norm: str, keyword_groups: tuple[tuple[str, ...], ...]) -> tuple[bool, list[str]]:
    matched: list[str] = []
    for grp in keyword_groups:
        hit = next((kw for kw in grp if kw.lower() in text_norm), None)
        if hit is None:
            return False, matched
        matched.append(hit)
    return True, matched


def verify_and_inspect_pdf(pdf_path: Path, spec: PaperSpec) -> tuple[bool, dict[str, Any]]:
    """Verify %PDF- header, size > 50 KB, >= 2 pages, and Page-1/2 keyword presence."""
    if not pdf_path.exists():
        return False, {"reason": "missing"}
    raw = pdf_path.read_bytes()
    if len(raw) <= 50 * 1024 or not raw.startswith(b"%PDF-"):
        return False, {"reason": "not_valid_pdf_bytes_or_too_small", "bytes": len(raw)}

    try:
        reader = PdfReader(str(pdf_path))
        n_pages = len(reader.pages)
        if n_pages < 2:
            return False, {"reason": "too_few_pages", "pages": n_pages}
        p1_raw = reader.pages[0].extract_text() or ""
        p2_raw = reader.pages[1].extract_text() or ""
    except Exception as exc:
        return False, {"reason": f"pypdf_read_error: {exc}"}

    p1_norm = _normalize_text(p1_raw)
    p12_norm = _normalize_text(p1_raw + " " + p2_raw)
    ok_p1, hits_p1 = _check_keywords(p1_norm, spec.keyword_groups)
    ok_p12, hits_p12 = _check_keywords(p12_norm, spec.keyword_groups)
    if not ok_p12:
        return False, {"reason": "keyword_mismatch", "p1_snippet": p1_norm[:220]}

    sha256 = hashlib.sha256(raw).hexdigest()
    return True, {
        "pages": n_pages,
        "size_mb": round(len(raw) / (1024.0 * 1024.0), 3),
        "sha256": sha256,
        "page1_keyword_match": ok_p1,
        "matched_keywords": hits_p1 if ok_p1 else hits_p12,
        "match_scope": "page1" if ok_p1 else "pages1_2",
    }


def _try_download_and_verify(
    client: PoliteClient,
    pdf_url: str,
    dest_path: Path,
    spec: PaperSpec,
) -> tuple[bool, dict[str, Any]]:
    resp = client.get(pdf_url)
    if resp is None or resp.status_code != 200:
        return False, {"reason": f"http_{resp.status_code if resp else 'none'}"}

    content = resp.content
    if len(content) <= 50 * 1024 or not content.startswith(b"%PDF-"):
        return False, {"reason": "non_pdf_payload"}

    tmp_path = dest_path.with_suffix(".tmp.pdf")
    tmp_path.write_bytes(content)
    ok, info = verify_and_inspect_pdf(tmp_path, spec)
    if ok:
        tmp_path.replace(dest_path)
        return True, info
    tmp_path.unlink(missing_ok=True)
    return False, info


def _resolve_arxiv(client: PoliteClient, spec: PaperSpec) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for q in spec.arxiv_queries:
        url = f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(q)}&start=0&max_results=5"
        resp = client.get(url)
        if resp is None or resp.status_code != 200:
            continue
        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError:
            continue
        for entry in root.findall("atom:entry", ns):
            raw_id = (entry.findtext("atom:id", "", ns) or "").strip()
            title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
            published = (entry.findtext("atom:published", "", ns) or "")[:4]
            authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
            arxiv_id = raw_id.split("/abs/")[-1].split("v")[0] if "/abs/" in raw_id else ""
            if arxiv_id:
                candidates.append({
                    "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    "landing_url": f"https://arxiv.org/abs/{arxiv_id}",
                    "title": title,
                    "authors_or_year": f"{authors[0]} et al. ({published})" if authors else published,
                    "source": "arXiv",
                })
    return candidates


def _resolve_openalex(client: PoliteClient, spec: PaperSpec) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    for q in spec.search_queries:
        resp = client.get("https://api.openalex.org/works", params={"search": q, "per-page": 5})
        if resp is None or resp.status_code != 200:
            continue
        for work in resp.json().get("results", []):
            title = work.get("title") or ""
            yr = str(work.get("publication_year") or "")
            auths = work.get("authorships") or []
            first_a = (auths[0].get("author", {}).get("display_name") or "") if auths else ""
            ay = f"{first_a} et al. ({yr})" if first_a and yr else yr
            landing = (work.get("primary_location") or {}).get("landing_page_url") or work.get("id") or ""

            pdf_urls: list[str] = []
            boa = work.get("best_oa_location") or {}
            if boa.get("pdf_url"):
                pdf_urls.append(boa["pdf_url"])
            for loc in work.get("locations") or []:
                if loc.get("pdf_url"):
                    pdf_urls.append(loc["pdf_url"])
            if (work.get("open_access") or {}).get("oa_url"):
                oa = work["open_access"]["oa_url"]
                if "arxiv.org/abs/" in oa:
                    pdf_urls.append(oa.replace("/abs/", "/pdf/") + ".pdf")
                else:
                    pdf_urls.append(oa)

            for pu in dict.fromkeys(pdf_urls):
                candidates.append({
                    "pdf_url": pu,
                    "landing_url": landing or pu,
                    "title": title,
                    "authors_or_year": ay,
                    "source": "OpenAlex",
                })
            if not pdf_urls and landing:
                candidates.append({
                    "pdf_url": "",
                    "landing_url": landing,
                    "title": title,
                    "authors_or_year": ay,
                    "source": "OpenAlex",
                })
    return candidates


def _resolve_semantic_scholar(client: PoliteClient, spec: PaperSpec) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    fields = "title,year,venue,openAccessPdf,externalIds,url,authors"
    for q in spec.search_queries:
        resp = client.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": q, "limit": 5, "fields": fields},
        )
        if resp is None or resp.status_code != 200:
            continue
        for item in resp.json().get("data", []):
            title = item.get("title") or ""
            yr = str(item.get("year") or "")
            auths = item.get("authors") or []
            ay = f"{auths[0].get('name', '')} et al. ({yr})" if auths and yr else yr
            ext = item.get("externalIds") or {}
            oa_pdf = (item.get("openAccessPdf") or {}).get("url") or ""
            landing = item.get("url") or ""
            pdf_urls: list[str] = []
            if ext.get("ArXiv"):
                pdf_urls.append(f"https://arxiv.org/pdf/{ext['ArXiv']}.pdf")
                landing = landing or f"https://arxiv.org/abs/{ext['ArXiv']}"
            if oa_pdf:
                pdf_urls.append(oa_pdf)
            for pu in dict.fromkeys(pdf_urls):
                candidates.append({
                    "pdf_url": pu,
                    "landing_url": landing or pu,
                    "title": title,
                    "authors_or_year": ay,
                    "source": "SemanticScholar",
                })
            if not pdf_urls and landing:
                candidates.append({
                    "pdf_url": "",
                    "landing_url": landing,
                    "title": title,
                    "authors_or_year": ay,
                    "source": "SemanticScholar",
                })
    return candidates


def _resolve_venue_archives(client: PoliteClient, spec: PaperSpec) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    if spec.venue_hint == "openreview":
        for q in spec.search_queries:
            resp = client.get("https://api2.openreview.org/notes/search", params={"query": q, "limit": 5})
            if resp and resp.status_code == 200:
                for note in resp.json().get("notes", []):
                    nid = note.get("id") or ""
                    title = ((note.get("content") or {}).get("title") or {}).get("value", "")
                    if nid:
                        candidates.append({
                            "pdf_url": f"https://openreview.net/pdf?id={nid}",
                            "landing_url": f"https://openreview.net/forum?id={nid}",
                            "title": title,
                            "authors_or_year": spec.venue_year,
                            "source": "OpenReview",
                        })
    elif spec.venue_hint == "aaai":
        resp = client.get("https://ojs.aaai.org/index.php/AAAI/search/search", params={"query": spec.short_name})
        if resp and resp.status_code == 200:
            for m in re.findall(r'href="(https://ojs\.aaai\.org/index\.php/AAAI/article/view/\d+)"', resp.text):
                candidates.append({
                    "pdf_url": m.replace("/view/", "/download/"),
                    "landing_url": m,
                    "title": spec.target_paper,
                    "authors_or_year": spec.venue_year,
                    "source": "AAAI_OJS",
                })
    elif spec.venue_hint in {"isca2025", "isca2026"}:
        yr = "2025" if spec.venue_hint == "isca2025" else "2026"
        idx_url = f"https://www.isca-archive.org/interspeech_{yr}/index.html"
        resp = client.get(idx_url)
        if resp and resp.status_code == 200:
            token = spec.short_name.lower()
            for href, link_txt in re.findall(r'href="([^"]+\.html)"[^>]*>([^<]+)<', resp.text, flags=re.IGNORECASE):
                if token in link_txt.lower() or token.replace("-", "") in href.lower():
                    abs_url = urllib.parse.urljoin(idx_url, href)
                    candidates.append({
                        "pdf_url": abs_url.replace(".html", ".pdf"),
                        "landing_url": abs_url,
                        "title": re.sub(r"\s+", " ", link_txt).strip(),
                        "authors_or_year": spec.venue_year,
                        "source": "ISCA_Archive",
                    })
    return candidates


def _candidate_title_plausible(cand_title: str, spec: PaperSpec) -> bool:
    if not cand_title:
        return True
    t_norm = _normalize_text(cand_title)
    key = spec.short_name.lower().split("/")[0].strip()
    if key in t_norm:
        return True
    if "naturalspeech 3" in t_norm or "facodec" in t_norm:
        return True
    if spec.short_name == "Hierarchical Audio Codec":
        return (
            ("hierarchical" in t_norm and ("codec" in t_norm or "phonetic" in t_norm))
            or ("factorized rvq-gan" in t_norm and "speech tokenization" in t_norm)
        )
    return False


def process_paper(
    client: PoliteClient,
    spec: PaperSpec,
    skip_existing: bool = True,
    prior_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dest = PDF_DIR / spec.filename
    print(f"\n[{spec.filename}] Target: {spec.target_paper} ({spec.venue_year})", flush=True)

    if skip_existing and dest.exists():
        ok, info = verify_and_inspect_pdf(dest, spec)
        if ok:
            print(f"  -> SKIP_EXISTING verified ({info['pages']}p, {info['size_mb']} MB)", flush=True)
            prior = prior_record or {}
            prior_src = prior.get("source_url") or str(dest)
            return {
                "filename": spec.filename,
                "short_name": spec.short_name,
                "target_paper": spec.target_paper,
                "venue_year": spec.venue_year,
                "priority_note": spec.priority_note,
                "status": "verified_downloaded",
                "resolved_title": prior.get("resolved_title") or spec.target_paper,
                "authors_or_year": prior.get("authors_or_year") or spec.venue_year,
                "source_url": prior_src,
                **info,
            }
        print(f"  -> Existing file failed check ({info}); re-resolving...", flush=True)
        dest.unlink(missing_ok=True)

    all_candidates: list[dict[str, str]] = []
    for resolver_name, resolver_fn in [
        ("arXiv", _resolve_arxiv),
        ("OpenAlex", _resolve_openalex),
        ("SemanticScholar", _resolve_semantic_scholar),
        ("VenueArchive", _resolve_venue_archives),
    ]:
        found = resolver_fn(client, spec)
        print(f"  - {resolver_name}: {len(found)} candidate(s)", flush=True)
        all_candidates.extend(found)
        for cand in found:
            pdf_url = cand.get("pdf_url") or ""
            if not pdf_url or not _candidate_title_plausible(cand.get("title", ""), spec):
                continue
            print(f"    trying PDF: {pdf_url}", flush=True)
            ok, info = _try_download_and_verify(client, pdf_url, dest, spec)
            if ok:
                print(f"    [VERIFIED] {dest.name} ({info['pages']}p, {info['size_mb']} MB, {info['match_scope']}: {info['matched_keywords']})", flush=True)
                return {
                    "filename": spec.filename,
                    "short_name": spec.short_name,
                    "target_paper": spec.target_paper,
                    "venue_year": spec.venue_year,
                    "priority_note": spec.priority_note,
                    "status": "verified_downloaded",
                    "resolved_title": cand.get("title") or spec.target_paper,
                    "authors_or_year": cand.get("authors_or_year") or spec.venue_year,
                    "source_url": pdf_url,
                    **info,
                }
            print(f"    [rejected] {info}", flush=True)

    # Honest fallback: choose best plausible landing URL found, else spec fallback search URL
    plausible_landings = [
        c for c in all_candidates
        if c.get("landing_url") and _candidate_title_plausible(c.get("title", ""), spec)
    ]
    best = plausible_landings[0] if plausible_landings else (all_candidates[0] if all_candidates else {})
    landing_url = best.get("landing_url") or spec.fallback_search_url
    print(f"  -> [manual_download_required] Best URL: {landing_url}", flush=True)
    return {
        "filename": spec.filename,
        "short_name": spec.short_name,
        "target_paper": spec.target_paper,
        "venue_year": spec.venue_year,
        "priority_note": spec.priority_note,
        "status": "manual_download_required",
        "resolved_title": best.get("title") or spec.target_paper,
        "authors_or_year": best.get("authors_or_year") or spec.venue_year,
        "source_url": landing_url,
        "pages": None,
        "size_mb": None,
        "sha256": None,
        "page1_keyword_match": False,
        "matched_keywords": [],
        "match_scope": None,
    }


def write_manifests(records: list[dict[str, Any]]) -> None:
    LIT_DIR.mkdir(parents=True, exist_ok=True)
    n_ok = sum(1 for r in records if r["status"] == "verified_downloaded")
    payload = {
        "total_papers": len(records),
        "verified_downloaded": n_ok,
        "manual_download_required": len(records) - n_ok,
        "papers": records,
    }
    MANIFEST_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Related Speech-Codec Literature Manifest",
        "",
        f"- **Verified Downloaded:** `{n_ok} / {len(records)}`",
        f"- **Manual Browser Download Required:** `{len(records) - n_ok} / {len(records)}`",
        "",
        "| # | Filename | Target Paper | Venue / Year | Status | Pages | Size (MB) | Page-1 Keyword Match | Source / Landing URL |",
        "| :---: | :--- | :--- | :--- | :--- | ---: | ---: | :---: | :--- |",
    ]
    for idx, r in enumerate(records, start=1):
        pages = str(r["pages"]) if r["pages"] is not None else "—"
        size_mb = f"{r['size_mb']:.2f}" if r["size_mb"] is not None else "—"
        p1_ok = "Yes" if r["page1_keyword_match"] else ("Pages 1–2" if r["status"] == "verified_downloaded" else "—")
        lines.append(
            f"| {idx} | `{r['filename']}` | {r['short_name']} ({r['priority_note']}) | {r['venue_year']} | "
            f"`{r['status']}` | {pages} | {size_mb} | {p1_ok} | {r['source_url']} |"
        )
    MANIFEST_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve, download, and verify 8 related speech-codec PDFs.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip papers already verified on disk.")
    args = parser.parse_args()

    prior_by_file: dict[str, dict[str, Any]] = {}
    if MANIFEST_JSON_PATH.exists():
        try:
            old_data = json.loads(MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
            prior_by_file = {p["filename"]: p for p in old_data.get("papers", [])}
        except Exception:
            prior_by_file = {}

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    client = PoliteClient(delay_sec=RATE_LIMIT_SEC)
    records = [
        process_paper(client, spec, skip_existing=args.skip_existing, prior_record=prior_by_file.get(spec.filename))
        for spec in PAPER_SPECS
    ]
    write_manifests(records)

    n_ok = sum(1 for r in records if r["status"] == "verified_downloaded")
    print(f"\nSUMMARY: verified_downloaded={n_ok}/{len(records)} manual_download_required={len(records)-n_ok}", flush=True)
    print("MANIFEST_JSON:", MANIFEST_JSON_PATH, flush=True)
    print("MANIFEST_MD:", MANIFEST_MD_PATH, flush=True)


if __name__ == "__main__":
    main()
