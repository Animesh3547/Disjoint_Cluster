"""Verification tests for the pruned, high-signal Professor Stage 1 Progress Report PDF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
MD_PATH = ROOT_DIR / "Docs" / "PROFESSOR_STAGE1_PROGRESS_REPORT.md"
PDF_PATH = ROOT_DIR / "Docs" / "Stage1_Research_Progress_Report_Workstation_Pitch.pdf"

SELECTED_FOUR_FIGS = [
    ROOT_DIR / "outputs" / "phase1" / "figures" / "fig2_dual_contingency_heatmaps.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig7_phase2b_training_curves.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig8_phase2b_frontier_progression.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig9_phase2b_before_vs_after_pca_tsne.png",
]


def test_selected_four_diagnostic_figures_readable() -> None:
    for fig in SELECTED_FOUR_FIGS:
        assert fig.exists(), f"Missing figure: {fig}"
        with Image.open(fig) as im:
            w, h = im.size
            assert w > 1000 and h > 800


def test_canonical_markdown_report_concise_and_complete() -> None:
    assert MD_PATH.exists()
    text = MD_PATH.read_text(encoding="utf-8")
    for required in [
        "1. Stage 1 Target, Core Geometric Rules, and Deliverable Output",
        "2. Methodology and Engineering Safeguards",
        "3. Prior Work Comparison: Spin, DC-Spin, PINT vs. Ours",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Future Experiment Plan: Completing Stage 1 (Phases 3 & 4) and Workstation Compute Request",
        "7. Comprehensive Stage 2 Deliverable: Conditioned Waveform Resynthesis for Publication Success",
        "3.7710",
        "~56 bps",
    ]:
        assert required in text, f"Missing section/marker in Markdown report: {required}"
    for forbidden in ["Appendix A", "~560 bps", "4.1216", "Plain-Language Summary"]:
        assert forbidden not in text, f"Found stale/redundant marker in Markdown report: {forbidden}"


def test_compiled_pdf_tight_pages_clean_typography_and_verified_numbers() -> None:
    assert PDF_PATH.exists()
    assert PDF_PATH.stat().st_size > 500_000, f"PDF too small: {PDF_PATH.stat().st_size} bytes"

    reader = PdfReader(str(PDF_PATH))
    assert 4 <= len(reader.pages) <= 8, f"Expected <= 8 pages after pruning, got {len(reader.pages)}"

    raw_text = " ".join((page.extract_text() or "") for page in reader.pages)
    full_text = " ".join(raw_text.split())

    for required in [
        "1. Stage 1 Target, Core Geometric Rules, and Deliverable Output",
        "2. Methodology and Engineering Safeguards",
        "3. Prior Work Comparison: Spin, DC-Spin, PINT vs. Ours",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Future Experiment Plan: Completing Stage 1 (Phases 3 & 4) and Workstation Compute Request",
        "7. Comprehensive Stage 2 Deliverable: Conditioned Waveform Resynthesis for Publication Success",
        "48.19",
        "48.37",
        "39.27",
        "0.3328",
        "0.7672",
        "25.74",
        "1,842.68",
        "3.7710",
        "382.2",
        "~56 bps",
        "Figure 2:",
        "Figure 7:",
        "Figure 8:",
        "Figure 9:",
        "Unit-HiFi-GAN",
        "ECAPA-TDNN",
    ]:
        assert required in full_text, f"Missing expected marker in compiled PDF text: {required}"

    for forbidden in [
        "Appendix A",
        "~560 bps",
        "4.1216",
        "C_i",
        "z_{1:T}",
        "Plain-Language Summary",
        "Figure 1:",
        "Figure 3:",
        "Figure 4:",
        "Figure 5:",
        "Figure 6:",
    ]:
        assert forbidden not in full_text, f"Found forbidden/redundant marker in compiled PDF text: {forbidden}"
