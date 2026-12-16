"""Verification tests for the Professor Stage 1 Progress Report & Stage 2 Roadmap PDF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
MD_PATH = ROOT_DIR / "Docs" / "PROFESSOR_STAGE1_PROGRESS_REPORT.md"
PDF_PATH = ROOT_DIR / "Docs" / "Stage1_Research_Progress_Report_Workstation_Pitch.pdf"

ALL_NINE_FIGS = [
    ROOT_DIR / "outputs" / "phase1" / "figures" / "fig1_purity_vs_leakage_frontier.png",
    ROOT_DIR / "outputs" / "phase1" / "figures" / "fig2_dual_contingency_heatmaps.png",
    ROOT_DIR / "outputs" / "phase1" / "figures" / "fig3_codebook_health_curves.png",
    ROOT_DIR / "outputs" / "phase1" / "figures" / "fig4_frozen_embeddings_pca_tsne.png",
    ROOT_DIR / "outputs" / "phase2" / "figures" / "fig5_before_vs_after_pca_tsne.png",
    ROOT_DIR / "outputs" / "phase2" / "figures" / "fig6_phase2_frontier_shift.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig7_phase2b_training_curves.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig8_phase2b_frontier_progression.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig9_phase2b_before_vs_after_pca_tsne.png",
]


def test_all_nine_diagnostic_figures_readable() -> None:
    for fig in ALL_NINE_FIGS:
        assert fig.exists(), f"Missing figure: {fig}"
        with Image.open(fig) as im:
            w, h = im.size
            assert w > 1000 and h > 800


def test_canonical_markdown_report_contains_all_sections() -> None:
    assert MD_PATH.exists()
    text = MD_PATH.read_text(encoding="utf-8")
    for required in [
        "1. Stage 1 Target, Core Geometric Rules, and Deliverable Output",
        "2. Methodology, Architectural Inspiration, and Experimental Engineering",
        "3. Positioning Against Prior Work: Spin, DC-Spin, and PINT",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Future Experiment Plan: Completing Stage 1 (Phases 3 & 4) and Workstation Compute Request",
        "7. Comprehensive Stage 2 Deliverable: Conditioned Waveform Resynthesis for Publication Success",
        "Appendix A",
    ]:
        assert required in text, f"Missing section in Markdown report: {required}"


def test_compiled_pdf_integrity_and_verified_numbers() -> None:
    assert PDF_PATH.exists()
    assert PDF_PATH.stat().st_size > 500_000, f"PDF too small: {PDF_PATH.stat().st_size} bytes"

    reader = PdfReader(str(PDF_PATH))
    assert len(reader.pages) >= 5
    full_text = " ".join((page.extract_text() or "") for page in reader.pages)
    full_text = " ".join(full_text.split())

    for marker in [
        "1. Stage 1 Target, Core Geometric Rules, and Deliverable Output",
        "2. Methodology, Architectural Inspiration, and Experimental Engineering",
        "3. Positioning Against Prior Work: Spin, DC-Spin, and PINT",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Future Experiment Plan: Completing Stage 1 (Phases 3 & 4) and Workstation Compute Request",
        "7. Comprehensive Stage 2 Deliverable: Conditioned Waveform Resynthesis for Publication Success",
        "Appendix A",
        "48.19",
        "48.37",
        "39.27",
        "0.3328",
        "0.7672",
        "25.74",
        "1,842.68",
        "382.2",
        "Unit-HiFi-GAN",
        "ECAPA-TDNN",
    ]:
        assert marker in full_text, f"Missing expected marker in compiled PDF text: {marker}"
