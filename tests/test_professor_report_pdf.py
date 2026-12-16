"""Gates A-E verification suite for the 2-color IEEE Professor Progress Report PDF
embedding the 4 unmodified full-color diagnostic figures (fig2, fig7, fig8, fig9).
"""

from __future__ import annotations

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


def test_gate_a_ieee_pdf_chrome_and_unmodified_full_color_figures() -> None:
    """Gate A: Strict 2-color IEEE PDF chrome on text/table pages + original full-color figures preserved."""
    builder_src = BUILDER_PATH.read_text(encoding="utf-8")
    assert "figures_ieee" not in builder_src, "PDF builder must embed original figures, not figures_ieee/"
    assert "DejaVuSerif" in builder_src
    assert 'GRID' not in builder_src, "Booktabs tables must have zero vertical GRID lines"
    for fig in ORIGINAL_FOUR_FIGS:
        assert fig.name in builder_src, f"Builder missing original figure reference: {fig.name}"
        assert fig.exists(), f"Missing original figure on disk: {fig}"
        with Image.open(fig) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.int16)
            w, h = im.size
            assert w > 1000 and h > 800
            # Verify original figures retain their real full-color data channels (not converted to grayscale)
            max_warm_spread = int(np.max(arr[:, :, 0] - arr[:, :, 2]))
            assert max_warm_spread > 40, f"{fig.name} appears grayscale instead of original full-color"

    reader = PdfReader(str(PDF_PATH))
    text_only_page_indices = [i for i, p in enumerate(reader.pages) if len(p.images) == 0]
    assert len(text_only_page_indices) >= 4, "Expected at least 4 text/table-only pages to audit"

    pdf_doc = pdfium.PdfDocument(str(PDF_PATH))
    for page_idx in text_only_page_indices:
        pil_img = pdf_doc[page_idx].render(scale=150.0 / 72.0).to_pil().convert("RGB")
        arr = np.asarray(pil_img, dtype=np.int16)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        is_neutral = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) <= 18
        is_ieee_blue = (b >= g) & (g >= r - 4) & ((r - b) <= 12)
        compliant_ratio = float(np.mean(is_neutral | is_ieee_blue))
        assert compliant_ratio >= 0.9995, (
            f"Text/table page {page_idx + 1} IEEE chrome purity {compliant_ratio:.5f} < 0.9995"
        )
    pdf_doc.close()


def test_gate_b_c_d_e_balanced_pages_clean_prose_and_verified_content() -> None:
    """Gates B-E: Balanced <=7 pages, anti-repetition, zero slop/shorthand, verified metrics."""
    assert MD_PATH.exists()
    md_text = MD_PATH.read_text(encoding="utf-8")
    assert "figures_ieee" not in md_text

    assert PDF_PATH.exists()
    assert PDF_PATH.stat().st_size > 500_000, f"PDF too small: {PDF_PATH.stat().st_size} bytes"

    reader = PdfReader(str(PDF_PATH))
    assert 5 <= len(reader.pages) <= 7, f"Expected 5-7 balanced pages, got {len(reader.pages)}"

    # Confirm no sparse orphan trailing page
    last_page_chars = len((reader.pages[-1].extract_text() or "").strip())
    assert last_page_chars >= 800, f"Trailing page too sparse ({last_page_chars} chars)"

    raw_text = " ".join((page.extract_text() or "") for page in reader.pages)
    full_text = " ".join(raw_text.split())

    # Gate C + E: Each core section present once cleanly & verified numbers / plain-English examples present
    required_sections = [
        "1. Stage 1 Goal, Cluster Rules, and Deliverable Output",
        "2. Methodology and Engineering Safeguards",
        "3. How Our Plan Differs From Spin, DC-Spin, and PINT",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Next Steps (Phases 3 and 4) and Workstation Compute Request",
        "7. Stage 2 Deliverable: Conditioned Waveform Resynthesis",
    ]
    for sec in required_sections:
        assert full_text.count(sec) == 1, f"Expected section '{sec}' exactly once, got {full_text.count(sec)}"

    for required_marker in [
        "48.19",
        "48.37",
        "39.27",
        "0.3328",
        "0.7672",
        "25.74",
        "16.63",
        "85.37",
        "35.50",
        "1,842.68",
        "3.7710",
        "382.2",
        "~56 bps",
        "5.967 s/step",
        "book chapters",
        "[14, 14, 88, 88]",
        "chin",
        "ship",
        "half-working",
        "backfires",
        "Figure 1:",
        "Figure 2:",
        "Figure 3:",
        "Figure 4:",
        "Unit-HiFi-GAN",
        "ECAPA-TDNN",
    ]:
        assert required_marker in full_text, f"Missing expected verified marker in PDF: {required_marker}"

    # Gate D: Zero AI-slop, raw shorthand, code bleed, or mismatched figure claims
    for banned in [
        "Appendix A",
        "~560 bps",
        "4.1216",
        "C_i",
        "z_{1:T}",
        "Δ_ABX",
        "utts",
        "spks",
        "Ph2A",
        "train_loss",
        "val_loss",
        "overfit_gap",
        "Pareto frontier",
        "pure-audio upstream",
        "gated, hypothesis-driven",
        "cohesive, defensible",
        "immutable static",
        "leveraging",
        "delving",
        "2-Color IEEE Figures",
        "Strict 2-Color IEEE Style",
    ]:
        assert banned not in full_text, f"Found banned shorthand/slop/stale claim in PDF: {banned}"
