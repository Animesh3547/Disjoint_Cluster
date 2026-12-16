"""Gates A-F verification suite for the pure Black-and-White academic PDF
embedding the 4 unmodified full-color diagnostic figures (fig2, fig7, fig8, fig9).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
BUILDER_PATH = ROOT_DIR / "src" / "build_professor_report_pdf.py"
MD_PATH = ROOT_DIR / "Docs" / "PROFESSOR_STAGE1_PROGRESS_REPORT.md"
PDF_PATH = ROOT_DIR / "Docs" / "Stage1_Research_Progress_Report_Workstation_Pitch.pdf"

ORIGINAL_FOUR_FIGS = [
    ROOT_DIR / "outputs" / "phase1" / "figures" / "fig2_dual_contingency_heatmaps.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig7_phase2b_training_curves.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig8_phase2b_frontier_progression.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig9_phase2b_before_vs_after_pca_tsne.png",
]


def test_gate_a_strict_black_and_white_pdf_chrome() -> None:
    """Gate A: 100% of PDF builder HexColors have R==G==B, and >=99.99% of text/table pixels are neutral gray."""
    builder_src = BUILDER_PATH.read_text(encoding="utf-8")
    hex_codes = re.findall(r'HexColor\(\s*["\']#([0-9A-Fa-f]{6})["\']\s*\)', builder_src)
    assert len(hex_codes) >= 6, "Expected monochrome HexColor palette definitions"
    for h in hex_codes:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        assert r == g == b, f"Found non-grayscale HexColor #{h} in PDF builder"

    rgb_calls = re.findall(r'Color\(\s*([^)]+)\)', builder_src)
    for call in rgb_calls:
        parts = [p.strip() for p in call.split(",")]
        if len(parts) >= 3:
            assert parts[0] == parts[1] == parts[2], f"Found non-grayscale Color({call})"

    reader = PdfReader(str(PDF_PATH))
    text_only_indices = [i for i, p in enumerate(reader.pages) if len(p.images) == 0]
    assert len(text_only_indices) >= 3, "Expected at least 3 text/table-only pages for pixel audit"

    pdf_doc = pdfium.PdfDocument(str(PDF_PATH))
    for page_idx in text_only_indices:
        arr = np.asarray(pdf_doc[page_idx].render(scale=2.0).to_pil().convert("RGB"), dtype=np.int16)
        spread = np.max(arr, axis=2) - np.min(arr, axis=2)
        gray_ratio = float(np.mean(spread <= 5))
        assert gray_ratio >= 0.9999, (
            f"Text/table page {page_idx + 1} pure B&W ratio {gray_ratio:.6f} < 0.9999"
        )
    pdf_doc.close()


def test_gate_b_unmodified_original_full_color_figures() -> None:
    """Gate B: Exact 4 original full-color figures referenced and intact on disk."""
    builder_src = BUILDER_PATH.read_text(encoding="utf-8")
    assert "figures_ieee" not in builder_src
    for fig in ORIGINAL_FOUR_FIGS:
        assert fig.name in builder_src, f"Builder missing original figure: {fig.name}"
        assert fig.exists(), f"Missing original figure: {fig}"
        with Image.open(fig) as im:
            w, h = im.size
            assert w > 1000 and h > 800
            arr = np.asarray(im.convert("RGB"), dtype=np.int16)
            assert int(np.max(arr[:, :, 0] - arr[:, :, 2])) > 40, f"{fig.name} is not full-color RGB"


def test_gate_c_d_e_f_balance_anti_repetition_prose_and_verified_metrics() -> None:
    """Gates C-F: 5-6 balanced pages, final page ink >=15%, <=2 repetitions, zero slop/paths, verified numbers."""
    assert MD_PATH.exists()
    md_text = MD_PATH.read_text(encoding="utf-8")
    assert "figures_ieee" not in md_text

    # Gate E sentence-length check on Markdown narrative body lines (exclude headers, tables, links)
    body_lines = [
        ln.strip() for ln in md_text.splitlines()
        if ln.strip()
        and not ln.strip().startswith("#")
        and not ln.strip().startswith("|")
        and not ln.strip().startswith("--- ")
        and ln.strip() != "---"
        and "file:///" not in ln
    ]
    body_blob = " ".join(body_lines)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s|$)", body_blob) if len(s.strip().split()) >= 4]
    mean_words = sum(len(s.split()) for s in sentences) / float(len(sentences))
    assert mean_words <= 24.0, f"Mean Markdown body sentence length {mean_words:.2f} > 24.0 words"

    assert PDF_PATH.exists()
    assert PDF_PATH.stat().st_size > 500_000, f"PDF too small: {PDF_PATH.stat().st_size} bytes"

    reader = PdfReader(str(PDF_PATH))
    assert 5 <= len(reader.pages) <= 6, f"Expected 5-6 balanced pages, got {len(reader.pages)}"

    # Gate C: Final page non-white ink coverage >= 15%
    pdf_doc = pdfium.PdfDocument(str(PDF_PATH))
    last_arr = np.asarray(pdf_doc[len(reader.pages) - 1].render(scale=2.0).to_pil().convert("L"), dtype=np.uint8)
    pdf_doc.close()
    ink_ratio = float(np.mean(last_arr < 245))
    assert ink_ratio >= 0.15, f"Final page ink coverage {ink_ratio:.4f} < 0.15 (too sparse)"

    raw_text = " ".join((page.extract_text() or "") for page in reader.pages)
    full_text = " ".join(raw_text.split())

    # Gate D: Anti-repetition maximum caps across entire PDF
    for token in ["48.19%", "39.27%", "0.7672", "25.74", "297.0", "1,842.68", "0.5568", "85.0%"]:
        cnt = full_text.count(token)
        assert cnt <= 2, f"Metric '{token}' repeated {cnt} times (> 2 cap)"

    # Gate E: Zero AI-slop, zero raw code paths, zero typos
    for banned in [
        "structured, milestone-based",
        "gated, hypothesis-driven",
        "pure-audio upstream",
        "cohesive, defensible",
        "immutable static",
        "Pareto",
        "programmatically verified",
        "emitting",
        "auditing",
        "watchdog",
        "guards against",
        "positions our tokenizer",
        "audio-only front end",
        "src/",
        "data/raw/",
        ".py",
        ".json",
        ".pt",
        "utts",
        "spks",
        "val_loss",
        "train_loss",
        "overfit_gap",
        "Ph2A",
        "ΔABX",
        "Δ_ABX",
        "2050.29",
        "~560 bps",
        "4.1216",
        "C_i",
        "z_{1:T}",
        "Cᵢ ∩ Cᵢ",
        "Plain-Language Summary",
    ]:
        assert banned not in full_text, f"Found banned phrase/code-path/typo in PDF: '{banned}'"

    # Gate F: Source fidelity, 7 Roman-numeral sections, verified JSON numbers, and plain-English examples
    for required in [
        "I. Stage 1 Goal, Cluster Rules, and Deliverable Output",
        "II. Methodology and Engineering Controls",
        "III. How Our Plan Differs From Spin, DC-Spin, and PINT",
        "IV. Experimental Results Through Phase 2",
        "V. Grounded Technical Risks and Current Limitations",
        "VI. Next Steps (Phases 3 and 4) and Workstation Compute Request",
        "VII. Stage 2 Deliverable: Conditioned Waveform Resynthesis",
        "48.19%",
        "39.27%",
        "48.71%",
        "0.5513",
        "0.5296",
        "0.3328",
        "0.7672",
        "25.74",
        "16.63",
        "85.37",
        "35.50",
        "2,050.29",
        "1,842.68",
        "3.7710",
        "382.2",
        "~56 bps",
        "book chapters",
        "[14, 14, 88, 88]",
        "chin",
        "gin",
        "ship",
        "measure",
        "backfires",
    ]:
        assert required in full_text, f"Missing expected marker in PDF: '{required}'"
