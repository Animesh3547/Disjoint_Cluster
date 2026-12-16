"""Verification tests for the IEEE-styled Professor Stage 1 Progress Report PDF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
MD_PATH = ROOT_DIR / "Docs" / "PROFESSOR_STAGE1_PROGRESS_REPORT.md"
PDF_PATH = ROOT_DIR / "Docs" / "Stage1_Research_Progress_Report_Workstation_Pitch.pdf"

IEEE_FIGS = [
    ROOT_DIR / "outputs" / "phase2b" / "figures_ieee" / "fig_ieee_1_contingency_heatmaps.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures_ieee" / "fig_ieee_2_training_health.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures_ieee" / "fig_ieee_3_frontier_trajectory.png",
    ROOT_DIR / "outputs" / "phase2b" / "figures_ieee" / "fig_ieee_4_before_after_tsne.png",
]


def test_ieee_figures_exist_and_strict_two_color_palette() -> None:
    """Confirm all 4 IEEE figures are readable and figs 1-3 have zero bright red/green/orange/yellow."""
    for fig in IEEE_FIGS:
        assert fig.exists(), f"Missing IEEE figure: {fig}"
        with Image.open(fig) as im:
            w, h = im.size
            assert w > 1000 and h > 800

    # Pixel-color audit on figs 1-3: allow only grayscale (R~G~B) or IEEE blue shades (B >= G >= R)
    for fig in IEEE_FIGS[:3]:
        with Image.open(fig) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.int16)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # Flag any non-neutral chromatic pixel that is warm (R - B > 15) or green-dominant (G - R > 15 and G - B > 10)
        warm_or_red = (r - b) > 15
        green_dom = ((g - r) > 15) & ((g - b) > 10)
        assert not np.any(warm_or_red), f"Detected red/orange/yellow pixels in {fig.name}"
        assert not np.any(green_dom), f"Detected green pixels in {fig.name}"


def test_canonical_markdown_human_prose_and_verified_numbers() -> None:
    assert MD_PATH.exists()
    text = MD_PATH.read_text(encoding="utf-8")
    for required in [
        "1. Stage 1 Goal, Cluster Rules, and Deliverable Output",
        "2. Methodology and Engineering Safeguards",
        "3. How Our Plan Differs From Spin, DC-Spin, and PINT",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Next Steps (Phases 3 and 4) and Workstation Compute Request",
        "7. Stage 2 Deliverable: Conditioned Waveform Resynthesis",
        "16.63",
        "85.37",
        "35.50",
        "3.7710",
        "~56 bps",
        "book chapters",
        "[14, 14, 88, 88]",
        "chin",
        "ship",
        "backfires",
    ]:
        assert required in text, f"Missing marker in Markdown report: {required}"


def test_compiled_pdf_layout_prose_and_zero_banned_strings() -> None:
    assert PDF_PATH.exists()
    assert PDF_PATH.stat().st_size > 500_000, f"PDF too small: {PDF_PATH.stat().st_size} bytes"

    reader = PdfReader(str(PDF_PATH))
    assert 5 <= len(reader.pages) <= 8, f"Expected 5-8 pages, got {len(reader.pages)}"

    raw_text = " ".join((page.extract_text() or "") for page in reader.pages)
    full_text = " ".join(raw_text.split())

    for required in [
        "1. Stage 1 Goal, Cluster Rules, and Deliverable Output",
        "2. Methodology and Engineering Safeguards",
        "3. How Our Plan Differs From Spin, DC-Spin, and PINT",
        "4. Experimental Results Through Phase 2",
        "5. Grounded Technical Risks and Current Limitations",
        "6. Next Steps (Phases 3 and 4) and Workstation Compute Request",
        "7. Stage 2 Deliverable: Conditioned Waveform Resynthesis",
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
        assert required in full_text, f"Missing expected marker in compiled PDF: {required}"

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
    ]:
        assert banned not in full_text, f"Found banned shorthand/phrase in compiled PDF: {banned}"
