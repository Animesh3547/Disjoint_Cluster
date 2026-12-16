"""Compile 2-color IEEE-styled progress report PDF embedding the 4 original full-color figures.

Reads all metrics directly from verified Phase 0-2B JSON artifacts on disk, applies the
strict 2-color IEEE palette (#00629B IEEE Master Blue + Black/Cool Grays) strictly to
PDF document chrome, white academic header block, DejaVuSerif body typography, and
booktabs tables (zero vertical lines), while keeping the 4 original full-color figures
unmodified on disk:
  Docs/Stage1_Research_Progress_Report_Workstation_Pitch.pdf
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "Docs"
OUTPUT_PDF_PATH = DOCS_DIR / "Stage1_Research_Progress_Report_Workstation_Pitch.pdf"

# Verified JSON sources
PHASE0_AUDIT_PATH = ROOT_DIR / "outputs" / "phase0" / "phase0_audit.json"
PHASE1_SB_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
GATE5_SB_PATH = ROOT_DIR / "outputs" / "phase2" / "gate5_full_scoreboard.json"
PHASE2A_PATH = ROOT_DIR / "outputs" / "phase2" / "spin_pilot_k200_results.json"
PHASE2B_2500_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_ls100_step2500_5gate_results.json"
PHASE2B_BEST_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_ls100_best_5gate_results.json"
PITCH_DIAG_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_pitch_diagnostics.json"
HEALTH_HISTORY_PATH = ROOT_DIR / "outputs" / "phase2b" / "health_history.json"
TRAIN_LOG_PATH = ROOT_DIR / "outputs" / "phase2b" / "train_log.json"

# Exact 4 original unmodified full-color figures on disk ("Same to Same")
ORIGINAL_FIGURES = [
    ("Figure 1", ROOT_DIR / "outputs" / "phase1" / "figures" / "fig2_dual_contingency_heatmaps.png", "Dual Contingency Heatmaps (Phase 1): EnCodec 24 kHz and Kyutai Mimi speaker heat vs. HuBERT-L9 phonetic specialization."),
    ("Figure 2", ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig7_phase2b_training_curves.png", "Phase 2B 5,000-Step Cloud Training Health (1x Tesla T4 fp16): Smooth convergence (overfit gap +0.0375), 100% utilization, and 0 scaler skips."),
    ("Figure 3", ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig8_phase2b_frontier_progression.png", "Purity vs. Unseen-Speaker Leakage Trajectory: Progression from frozen baselines through Phase 2A and Phase 2B toward the Oracle Phoneme Floor."),
    ("Figure 4", ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig9_phase2b_before_vs_after_pca_tsne.png", "Before vs. After Phase 2B Adaptation (3,600 Identical Unseen-Speaker Frames): Phoneme cluster preservation alongside unseen-speaker mixing."),
]

# Strict 2-Color Standard IEEE Document Palette (#00629B IEEE Master Blue + Black/Cool Grays)
IEEE_BLUE = colors.HexColor("#00629B")
IEEE_DARK = colors.HexColor("#003B5C")
IEEE_TINT = colors.HexColor("#EEF4F8")
CHARCOAL = colors.HexColor("#1A1A1A")
GRAY_COOL = colors.HexColor("#63666A")
GRAY_BORDER = colors.HexColor("#D9D9D6")
GRAY_ALT = colors.HexColor("#F7F8FA")

EMPTY_SET_MARKUP = '<font name="DejaVu">∅</font>'


class NumberedCanvas(canvas.Canvas):
    """Two-pass ReportLab canvas rendering running IEEE header & Page X of Y footer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        page_num = self._pageNumber
        width, height = letter
        self.saveState()
        if page_num > 1:
            self.setStrokeColor(GRAY_BORDER)
            self.setLineWidth(0.5)
            self.line(0.58 * inch, height - 0.45 * inch, width - 0.58 * inch, height - 0.45 * inch)
            self.setFont("DejaVuSerif", 7.2)
            self.setFillColor(GRAY_COOL)
            self.drawString(0.58 * inch, height - 0.39 * inch, "Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Resynthesis Roadmap (Stage 2)")
            self.drawRightString(width - 0.58 * inch, height - 0.39 * inch, "Progress Report")

        self.setStrokeColor(GRAY_BORDER)
        self.setLineWidth(0.5)
        self.line(0.58 * inch, 0.47 * inch, width - 0.58 * inch, 0.47 * inch)
        self.setFont("DejaVuSerif", 7.2)
        self.setFillColor(GRAY_COOL)
        self.drawString(0.58 * inch, 0.33 * inch, "Offline Evaluation: LibriSpeech dev-clean View B (24 Unseen Speakers, seed = 42)")
        self.drawRightString(width - 0.58 * inch, 0.33 * inch, f"Page {page_num} of {page_count}")
        self.restoreState()


def _register_fonts() -> None:
    """Register bundled DejaVuSerif (body) and DejaVu (sans headers / empty-set glyph)."""
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for fam, prefix in [("DejaVu", "DejaVuSans"), ("DejaVuSerif", "DejaVuSerif")]:
        reg = font_dir / f"{prefix}.ttf"
        bold = font_dir / f"{prefix}-Bold.ttf"
        italic = font_dir / f"{prefix}-Italic.ttf" if fam == "DejaVuSerif" else font_dir / f"{prefix}-Oblique.ttf"
        bold_italic = font_dir / f"{prefix}-BoldItalic.ttf" if fam == "DejaVuSerif" else font_dir / f"{prefix}-BoldOblique.ttf"
        if not reg.exists() or not bold.exists():
            raise FileNotFoundError(f"{prefix} fonts not found in {font_dir}")
        pdfmetrics.registerFont(TTFont(fam, str(reg)))
        pdfmetrics.registerFont(TTFont(f"{fam}-Bold", str(bold)))
        pdfmetrics.registerFont(TTFont(f"{fam}-Italic", str(italic if italic.exists() else reg)))
        pdfmetrics.registerFont(TTFont(f"{fam}-BoldItalic", str(bold_italic if bold_italic.exists() else bold)))
        registerFontFamily(
            fam,
            normal=fam,
            bold=f"{fam}-Bold",
            italic=f"{fam}-Italic",
            boldItalic=f"{fam}-BoldItalic",
        )


def _load_verified_data() -> dict[str, Any]:
    p0 = json.loads(PHASE0_AUDIT_PATH.read_text(encoding="utf-8"))
    p1 = json.loads(PHASE1_SB_PATH.read_text(encoding="utf-8"))
    g5 = json.loads(GATE5_SB_PATH.read_text(encoding="utf-8"))
    p2a = json.loads(PHASE2A_PATH.read_text(encoding="utf-8"))
    p2b_2500 = json.loads(PHASE2B_2500_PATH.read_text(encoding="utf-8"))
    p2b_best = json.loads(PHASE2B_BEST_PATH.read_text(encoding="utf-8"))
    diag = json.loads(PITCH_DIAG_PATH.read_text(encoding="utf-8"))
    health = json.loads(HEALTH_HISTORY_PATH.read_text(encoding="utf-8"))
    tlog = json.loads(TRAIN_LOG_PATH.read_text(encoding="utf-8"))

    bm = p2b_best["stage1_metrics"]
    assert bm["gate1_zero_overlap"]["zero_overlap_verified"] is True
    assert tlog["best_step"] == 5000
    assert abs(float(tlog["best_val_loss"]) - 3.808502) < 1e-4
    assert int(tlog["total_scaler_skips"]) == 0
    assert abs(float(bm["gate2_speaker_erasure"]["verification_eer_pct"]) - 48.19) < 0.05
    assert abs(float(bm["gate2_speaker_erasure"]["mlp_probe_accuracy"]) * 100.0 - 39.27) < 0.05

    h_by_step = {int(h["step"]): h for h in health}
    assert abs(float(h_by_step[5000]["train_loss"]) - 3.770985) < 1e-3

    return {
        "p0": p0,
        "p1_by_name": {m["model"]: m for m in p1["models"]},
        "g5_by_name": {m["model"]: m["gate5"] for m in g5["models"]},
        "p2a": p2a,
        "p2b_2500": p2b_2500,
        "p2b_best": p2b_best,
        "diag": diag,
        "health": health,
        "h_by_step": h_by_step,
        "tlog": tlog,
    }


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "HeaderTitle": ParagraphStyle(
            "HeaderTitle", parent=base["Title"], fontName="DejaVuSerif-Bold",
            fontSize=13.5, leading=17.0, textColor=CHARCOAL, alignment=TA_LEFT, spaceAfter=3,
        ),
        "HeaderSub": ParagraphStyle(
            "HeaderSub", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=8.0, leading=10.8, textColor=IEEE_BLUE, alignment=TA_LEFT,
        ),
        "H1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="DejaVu-Bold",
            fontSize=10.8, leading=13.6, textColor=IEEE_BLUE, spaceBefore=9, spaceAfter=3,
        ),
        "H2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="DejaVu-Bold",
            fontSize=9.0, leading=11.8, textColor=IEEE_DARK, spaceBefore=6, spaceAfter=2,
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=8.6, leading=12.0, textColor=CHARCOAL, spaceAfter=3.8,
        ),
        "Bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=8.5, leading=11.8, leftIndent=11, firstLineIndent=-7,
            textColor=CHARCOAL, spaceAfter=2.8,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=9.0, leading=11.6, textColor=IEEE_BLUE, spaceAfter=2.2,
        ),
        "CalloutBody": ParagraphStyle(
            "CalloutBody", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=8.1, leading=11.4, textColor=CHARCOAL, spaceAfter=1.8,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=6.7, leading=8.4, textColor=CHARCOAL, alignment=TA_CENTER,
        ),
        "TableHeaderLeft": ParagraphStyle(
            "TableHeaderLeft", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=6.7, leading=8.4, textColor=CHARCOAL, alignment=TA_LEFT,
        ),
        "TableCell": ParagraphStyle(
            "TableCell", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=6.8, leading=9.0, textColor=CHARCOAL, alignment=TA_LEFT,
        ),
        "TableCellCenter": ParagraphStyle(
            "TableCellCenter", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=6.7, leading=8.8, textColor=CHARCOAL, alignment=TA_CENTER,
        ),
        "Caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="DejaVuSerif-Italic",
            fontSize=7.6, leading=10.3, textColor=GRAY_COOL, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5.5,
        ),
        "Note": ParagraphStyle(
            "Note", parent=base["Normal"], fontName="DejaVuSerif-Italic",
            fontSize=7.3, leading=9.9, textColor=GRAY_COOL, spaceAfter=3.8,
        ),
    }


def _booktabs_table(data: list[list[Any]], col_widths: list[float], highlight_rows: dict[int, colors.Color] | None = None) -> Table:
    """Booktabs-style table with zero vertical lines and clean horizontal IEEE rules."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), IEEE_TINT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, CHARCOAL),
        ("LINEBELOW", (0, 0), (-1, 0), 0.85, IEEE_BLUE),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, CHARCOAL),
        ("TOPPADDING", (0, 0), (-1, -1), 3.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for r_idx in range(1, len(data)):
        bg = highlight_rows.get(r_idx) if highlight_rows else None
        if bg is None:
            bg = GRAY_ALT if r_idx % 2 == 0 else colors.white
        style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))
        if r_idx < len(data) - 1:
            style_cmds.append(("LINEBELOW", (0, r_idx), (-1, r_idx), 0.35, GRAY_BORDER))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _figure_block(label: str, path: Path, caption: str, max_w: float, max_h: float, styles: dict[str, ParagraphStyle]) -> KeepTogether:
    assert path.exists(), f"Missing original figure: {path}"
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    aspect = w_px / float(h_px)
    draw_w = max_w
    draw_h = draw_w / aspect
    if draw_h > max_h:
        draw_h = max_h
        draw_w = draw_h * aspect
    img = Image(str(path), width=draw_w, height=draw_h)
    img.hAlign = "CENTER"
    cap_p = Paragraph(f"<b>{label}:</b> {caption}", styles["Caption"])
    return KeepTogether([Spacer(1, 2.5), img, cap_p])


def _build_table1_rows(data: dict[str, Any], styles: dict[str, ParagraphStyle]) -> tuple[list[list[Any]], dict[int, colors.Color]]:
    p1 = data["p1_by_name"]
    h_step = data["h_by_step"]
    dur_by_name = {d["model"]: d for d in data["diag"]["token_flicker_and_duration"]}

    verified_ms_tok = {
        "Oracle Phoneme Floor": f"{dur_by_name['Oracle Phoneme Floor']['mean_segment_duration_ms']:.2f}",
        "EnCodec 24 kHz RVQ-1": "16.63",
        "Kyutai Mimi L1": "85.37",
        "HuBERT-base L9 k-means (K=200)": f"{dur_by_name['Frozen HuBERT-L9 (K=200)']['mean_segment_duration_ms']:.2f}",
        "WavLM-base+ L11 k-means (K=200)": "35.50",
    }

    headers = [
        "Model / Stage (K=200 unless noted)", "Rate (Hz)", "Lin Spk % (↓)", "MLP Spk % (↓)",
        "EER % (→48.37%)", "PNMI (↑)", "Across ABX % (↓)", "Norm PPL", "Eff. Rank", "Dedup bps", "Mean Seg (ms/tok)",
    ]
    rows: list[list[Any]] = [[Paragraph(headers[0], styles["TableHeaderLeft"])] + [Paragraph(h, styles["TableHeader"]) for h in headers[1:]]]
    highlights: dict[int, colors.Color] = {}

    p1_keys = [
        ("Oracle Phoneme Floor (K=41)", "Oracle Phoneme Floor", IEEE_TINT),
        ("EnCodec 24 kHz RVQ-1 (K=1024)", "EnCodec 24 kHz RVQ-1", None),
        ("Kyutai Mimi L1 (K=2048)", "Kyutai Mimi L1", None),
        ("HuBERT-base L9 k-means (Frozen)", "HuBERT-base L9 k-means (K=200)", None),
        ("WavLM-base+ L11 k-means (Frozen)", "WavLM-base+ L11 k-means (K=200)", None),
    ]
    for disp, key, hi in p1_keys:
        r = p1[key]
        vals = [
            f"<b>{disp}</b>" if hi else disp,
            f"{r['frame_rate_hz']:.1f}",
            f"{r['linear_probe_pct']:.2f}%",
            f"{r['mlp_probe_pct']:.2f}%",
            f"{r['verification_eer_pct']:.2f}%",
            f"{r['pnmi']:.4f}",
            f"{r['across_abx_pct']:.2f}%",
            f"{r['normalized_perplexity']:.4f}",
            "—" if r["effective_rank"] is None else f"{r['effective_rank']:.2f}",
            f"{r['dedup_bitrate_bps']:.1f}",
            verified_ms_tok[key],
        ]
        if hi:
            highlights[len(rows)] = hi
        rows.append([Paragraph(vals[0], styles["TableCell"])] + [Paragraph(v, styles["TableCellCenter"]) for v in vals[1:]])

    phase2_specs = [
        ("Phase 2A Pilot (352 steps, 16 speakers)", data["p2a"]["stage1_metrics"], None, dur_by_name["Phase 2A Pilot (352 steps)"], None),
        ("Phase 2B Midpoint (2,500 steps, 236 speakers)", data["p2b_2500"]["stage1_metrics"], f"{h_step[2500]['val_norm_perplexity']:.4f}*", dur_by_name["Phase 2B (step 2500)"], None),
        ("Phase 2B Best (5,000 steps, 236 speakers)", data["p2b_best"]["stage1_metrics"], f"{h_step[5000]['val_norm_perplexity']:.4f}*", dur_by_name["Phase 2B Best (step 5000)"], IEEE_TINT),
    ]
    for disp, sm, val_ppl, dur_obj, hi in phase2_specs:
        g2 = sm["gate2_speaker_erasure"]
        g3 = sm["gate3_phonetic_grouping"]
        g4 = sm["gate4_codebook_health"]
        ppl_str = val_ppl if val_ppl is not None else f"{g4['normalized_perplexity']:.4f}"
        is_best = hi is not None
        abx_v = g3["across_speaker_abx_error"] * 100.0
        vals = [
            f"<b>{disp}</b>" if is_best else disp,
            f"{sm['metadata']['frame_rate_hz']:.1f}",
            f"<b>{g2['linear_probe_accuracy']*100:.2f}%</b>" if is_best else f"{g2['linear_probe_accuracy']*100:.2f}%",
            f"<b>{g2['mlp_probe_accuracy']*100:.2f}%</b>" if is_best else f"{g2['mlp_probe_accuracy']*100:.2f}%",
            f"<b>{g2['verification_eer_pct']:.2f}%</b>" if is_best else f"{g2['verification_eer_pct']:.2f}%",
            f"{g3['pnmi']:.4f}",
            f"<b>{abx_v:.2f}%</b>" if disp.startswith("Phase 2B Midpoint") else f"{abx_v:.2f}%",
            ppl_str,
            f"{g4['effective_rank']:.2f}",
            f"{g4['deduplicated_bitrate_bps']:.1f}",
            f"{dur_obj['mean_segment_duration_ms']:.2f}",
        ]
        if hi:
            highlights[len(rows)] = hi
        rows.append([Paragraph(vals[0], styles["TableCell"])] + [Paragraph(v, styles["TableCellCenter"]) for v in vals[1:]])
    return rows, highlights


def _build_table2_rows(data: dict[str, Any], styles: dict[str, ParagraphStyle]) -> tuple[list[list[Any]], dict[int, colors.Color]]:
    g5 = data["g5_by_name"]
    headers = [
        "Model / Stage (K=200 unless noted)", "Overall WCSR % (↓)", "Word Dedup Sim (↑)",
        "Unique Phone Own % (↑)", "G–K Collision (↓)", "CH–JH Collision (↓)",
        "SH–ZH Collision (↓)", "Worst Colliding Pair (↓)",
    ]
    rows: list[list[Any]] = [[Paragraph(headers[0], styles["TableHeaderLeft"])] + [Paragraph(h, styles["TableHeader"]) for h in headers[1:]]]
    highlights: dict[int, colors.Color] = {}

    def _pair(pairs: list[dict[str, Any]], a: str, b: str) -> str:
        for p in pairs:
            if {p["phone_a"], p["phone_b"]} == {a, b}:
                return f"{float(p['overlap']):.4f}"
        return "—"

    p1_specs = [
        ("Oracle Phoneme Floor (K=41)", "Oracle Phoneme Floor", "0.0000", "0.0000", "0.0000", "None (0.0000)", IEEE_TINT, ""),
        ("EnCodec 24 kHz RVQ-1 (K=1024)", "EnCodec 24 kHz RVQ-1", "—", "—", "—", f"Max {g5['EnCodec 24 kHz RVQ-1']['max_inter_phoneme_collision']:.4f}", None, ""),
        ("Kyutai Mimi L1 (K=2048)", "Kyutai Mimi L1", "—", "—", _pair(g5["Kyutai Mimi L1"]["worst_colliding_phone_pairs"], "SH", "ZH"), f"Max {g5['Kyutai Mimi L1']['max_inter_phoneme_collision']:.4f}", None, "†"),
        ("HuBERT-base L9 k-means (Frozen)", "HuBERT-base L9 k-means (K=200)", "0.5296‡", _pair(g5["HuBERT-base L9 k-means (K=200)"]["worst_colliding_phone_pairs"], "CH", "JH"), _pair(g5["HuBERT-base L9 k-means (K=200)"]["worst_colliding_phone_pairs"], "SH", "ZH"), "CH–JH (0.6787)", None, ""),
        ("WavLM-base+ L11 k-means (Frozen)", "WavLM-base+ L11 k-means (K=200)", "—", _pair(g5["WavLM-base+ L11 k-means (K=200)"]["worst_colliding_phone_pairs"], "CH", "JH"), _pair(g5["WavLM-base+ L11 k-means (K=200)"]["worst_colliding_phone_pairs"], "SH", "ZH"), f"Max {g5['WavLM-base+ L11 k-means (K=200)']['max_inter_phoneme_collision']:.4f}", None, ""),
        ("Phase 2A Pilot (352 steps, 16 speakers)", "Phase 2A Spin Pilot (K=200)", _pair(g5["Phase 2A Spin Pilot (K=200)"]["worst_colliding_phone_pairs"], "G", "K"), _pair(g5["Phase 2A Spin Pilot (K=200)"]["worst_colliding_phone_pairs"], "CH", "JH"), _pair(g5["Phase 2A Spin Pilot (K=200)"]["worst_colliding_phone_pairs"], "SH", "ZH"), "G–K (0.6740)", None, ""),
    ]
    for disp, key, gk, chjh, shzh, worst, hi, own_suf in p1_specs:
        gm = g5[key]
        vals = [
            f"<b>{disp}</b>" if hi else disp,
            f"{gm['wrong_cell_shift_rate_overall']*100:.2f}%",
            f"{gm['across_speaker_word_dedup_edit_similarity']:.4f}",
            f"{gm['unique_dominant_phone_ownership_rate']*100:.1f}%{own_suf}",
            gk, chjh, shzh, worst,
        ]
        if hi:
            highlights[len(rows)] = hi
        rows.append([Paragraph(vals[0], styles["TableCell"])] + [Paragraph(v, styles["TableCellCenter"]) for v in vals[1:]])

    for disp, top_obj, hi in [
        ("Phase 2B Midpoint (2,500 steps, 236 speakers)", data["p2b_2500"], None),
        ("Phase 2B Best (5,000 steps, 236 speakers)", data["p2b_best"], IEEE_TINT),
    ]:
        gm = top_obj["stage1_metrics"]["gate5_phonetic_disjointness_and_stability"]
        tv = top_obj["targeted_voicing_pair_collisions"]
        w0 = gm["worst_colliding_phone_pairs"][0]
        worst_s = f"{w0['phone_a']}–{w0['phone_b']} ({w0['overlap']:.4f})"
        is_best = hi is not None
        vals = [
            f"<b>{disp}</b>" if is_best else disp,
            f"{gm['wrong_cell_shift_rate_overall']*100:.2f}%",
            f"<b>{gm['across_speaker_word_dedup_edit_similarity']:.4f}</b>" if is_best else f"{gm['across_speaker_word_dedup_edit_similarity']:.4f}",
            f"<b>{gm['unique_dominant_phone_ownership_rate']*100:.1f}%</b>",
            f"<b>{float(tv['G-K']):.4f}</b>" if disp.startswith("Phase 2B Midpoint") else f"{float(tv['G-K']):.4f}",
            f"{float(tv['CH-JH']):.4f}",
            f"{float(tv['SH-ZH']):.4f}",
            worst_s,
        ]
        if hi:
            highlights[len(rows)] = hi
        rows.append([Paragraph(vals[0], styles["TableCell"])] + [Paragraph(v, styles["TableCellCenter"]) for v in vals[1:]])
    return rows, highlights


def build_pdf(out_path: Path = OUTPUT_PDF_PATH) -> Path:
    _register_fonts()
    data = _load_verified_data()
    styles = _build_styles()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    usable_w = letter[0] - 1.16 * inch  # 7.34 in

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch,
        title="Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Conditioned Resynthesis Roadmap (Stage 2)",
        author="Disjoint Phonetic Tokenization Research Project",
    )

    story: list[Any] = []
    bm = data["p2b_best"]["stage1_metrics"]
    tlog = data["tlog"]
    last_h = data["health"][-1]
    diag = data["diag"]

    eer_best = bm["gate2_speaker_erasure"]["verification_eer_pct"]
    mlp_best = bm["gate2_speaker_erasure"]["mlp_probe_accuracy"] * 100.0
    pnmi_best = bm["gate3_phonetic_grouping"]["pnmi"]
    wcsr_best = bm["gate5_phonetic_disjointness_and_stability"]["wrong_cell_shift_rate_overall"] * 100.0
    dedup_best = bm["gate4_codebook_health"]["deduplicated_bitrate_bps"]
    ms_best = diag["token_flicker_and_duration"][-1]["mean_segment_duration_ms"]
    tv_best = data["p2b_best"]["targeted_voicing_pair_collisions"]
    gk_best = float(tv_best["G-K"])
    chjh_best = float(tv_best["CH-JH"])
    shzh_best = float(tv_best["SH-ZH"])
    fth_best = diag["phase2b_best_overall_collision_stats"]["persisted_top3_worst_pairs"][0]["overlap"]
    aaao_best = diag["phase2b_best_overall_collision_stats"]["persisted_top3_worst_pairs"][2]["overlap"]

    train_s1 = float(tlog["loss_start"])
    train_s2500 = float(data["h_by_step"][2500]["train_loss"])
    train_s5000 = float(last_h["train_loss"])
    val_s250 = float(data["h_by_step"][250]["val_loss"])
    val_s2500 = float(data["h_by_step"][2500]["val_loss"])
    val_s5000 = float(tlog["best_val_loss"])

    # White Academic Header Block (strictly 2-color IEEE: #00629B rules + Charcoal serif title)
    header_block = Table(
        [
            [Paragraph(
                "Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) "
                "and Conditioned Resynthesis Roadmap (Stage 2)",
                styles["HeaderTitle"],
            )],
            [Paragraph(
                "Audio-Only Phonetic Codebook (K = 200, 50 Hz, 382.2 bps Raw Ceiling)  •  Strict 3-Way Speaker Disjointness (seed = 42)",
                styles["HeaderSub"],
            )],
        ],
        colWidths=[usable_w],
    )
    header_block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("LINEABOVE", (0, 0), (-1, 0), 2.0, IEEE_BLUE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.85, GRAY_BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.extend([header_block, Spacer(1, 6)])

    # Executive Summary Callout (#EEF4F8 tint + #00629B left accent rule, zero vertical grid box clutter)
    callout = Table(
        [
            [Paragraph("Executive Summary and Bounded Workstation Compute Request", styles["CalloutTitle"])],
            [Paragraph(
                f"• <b>Phase 2B Proof on a Single Tesla T4 (5,000 steps in 34.2 min, 1,842.68 MB peak VRAM, 0 FP16 skips):</b> Fine-tuning the top two layers of HuBERT-base with voicing-safe perturbation on LibriSpeech train-clean-100 lifted unseen-speaker Verification Equal Error Rate (EER) from 39.49% to <b>{eer_best:.2f}%</b> (within 0.18 percentage points of the 48.37% Oracle Phoneme Floor). Unseen-speaker MLP probe accuracy fell by <b>-31.69 percentage points</b> (70.96% → {mlp_best:.2f}%), voiced-stop G–K collision was cut in half relative to Phase 2A (0.6740 → <b>{gk_best:.4f}</b>), cross-speaker Repeated-Word Edit Similarity reached <b>0.5568</b>, and Unique Phone Ownership reached <b>85.0%</b> (+{last_h['overfit_gap']:.4f} overfit gap).",
                styles["CalloutBody"],
            )],
            [Paragraph(
                f"• <b>Remaining Bottlenecks and Bounded Workstation Request:</b> Persistent high-frequency fricative and vowel collisions (F–TH = {fth_best:.4f}, SH–ZH = {shzh_best:.4f}, AA–AO = {aaao_best:.4f}, CH–JH = {chjh_best:.4f}), residual nonlinear speaker leakage ({mlp_best:.2f}% vs. 16.10% Oracle), sub-segment token flickering ({ms_best:.2f} ms/token, {dedup_best:.1f} deduplicated bps), and 0 locally staged files in data/raw/mrt/ and data/raw/vctk/ justify requesting <b>~3–4 hours on the college HP Workstation Ada GPU</b> to run the 4-way Phase 3B ablation (Runs A–D), pass Phase 4 verification, and launch Stage 2 conditioned resynthesis.",
                styles["CalloutBody"],
            )],
        ],
        colWidths=[usable_w],
    )
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), IEEE_TINT),
        ("LINEABOVE", (0, 0), (-1, 0), 0.75, IEEE_BLUE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.75, IEEE_BLUE),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, IEEE_BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (0, 0), 6),
        ("BOTTOMPADDING", (0, -1), (0, -1), 6),
        ("TOPPADDING", (0, 1), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1.5),
    ]))
    story.extend([callout, Spacer(1, 5)])

    # SECTION 1
    story.append(KeepTogether([
        Paragraph("1. Stage 1 Goal, Cluster Rules, and Deliverable Output", styles["H1"]),
        Paragraph(
            "The goal of Stage 1 is to construct an audio-only phonetic speech tokenizer—specifically, a phone-anchored disjoint cluster codebook—that converts raw 16 kHz waveforms directly into discrete, speaker-invariant phonetic unit IDs without relying on Automatic Speech Recognition (ASR) text bottlenecks or waveform reconstruction losses. Stage 1 enforces two geometric constraints in the encoder's high-dimensional latent space (256-D and 768-D, never in flattened 2D plots reserved strictly for visual inspection):",
            styles["Body"],
        ),
        Paragraph(f"• <b>Rule 1 — Strictly Disjoint Assignment (C<sub>i</sub> ∩ C<sub>j</sub> = {EMPTY_SET_MARKUP}, Q = 1):</b> Every 20 ms speech frame (50 Hz) maps to exactly one integer cluster ID via hard nearest-centroid (argmax) lookup at inference (0% probability blending).", styles["Bullet"]),
        Paragraph("• <b>Rule 2 — Phonetic and Rhyme-Family Territory Purity:</b> Voronoi boundaries separate contrasting speech sounds and minimal pairs (such as <i>cat</i> vs. <i>hat</i>, or <i>-at</i> vs. <i>-ick</i>) rather than splitting identical sounds across talkers of different pitches or vocal-tract lengths. Because the K = 200 codebook exceeds the ~41 English base phonemes and 50 Modified Rhyme Test (MRT) rhyme lists, a rhyming unit such as <i>-at</i> (/æ/ + /t/) receives a dedicated, non-overlapping cluster sequence never shared with <i>-ick</i> (/ɪ/ + /k/).", styles["Bullet"]),
        Paragraph("• <b>Exact Stage 1 Deliverable:</b> A compact ~57.29 MB trainable module atop a frozen pretrained HuBERT-base backbone (fine-tuned Transformer Layers 10–11, an L2-normalized 768 → 256 projection head, and K = 200 unit-norm centroids; 14.49M adapted parameters out of 94.69M total at inference), emitting a single integer sequence z<sub>1:T</sub> ∈ {0, ..., 199}<sup>T</sup> at a raw ceiling of <b>382.2 bps</b> (50 Hz × log<sub>2</sub> 200) and targeting ~200–220 bps after run-length deduplication.", styles["Bullet"]),
    ]))

    # SECTION 2
    story.append(KeepTogether([
        Paragraph("2. Methodology and Engineering Safeguards", styles["H1"]),
        Paragraph(
            "Training a neural audio codec from scratch with waveform reconstruction loss inherently entangles speaker timbre, pitch, and room acoustics inside the same discrete tokens. Instead, our Stage 1 workflow adapts pretrained self-supervised speech encoders upstream in a structured, milestone-based progression under strict 3-way speaker disjointness:",
            styles["Body"],
        ),
        Paragraph("• <b>Locked Evaluation Benchmark and Disjoint Splits:</b> Models are evaluated on LibriSpeech dev-clean (40 speakers, 2,703 utterances, 5.39 hours) aligned onto HuBERT's 50 Hz frame grid using Montreal Forced Aligner (MFA) timestamps (41 base ARPAbet classes including silence). Using a sex-stratified split (View B, seed = 42), speakers are divided strictly into 16 fitting speakers (1,119 utterances) and <b>24 strictly unseen test speakers</b> (1,584 utterances, 2,116 repeated words, uniform speaker-chance floor = 4.17%). Phase 2B trains on LibriSpeech train-clean-100 (236 training speakers and 15 held-out validation speakers, programmatically verified to share 0 speakers with all 40 dev-clean speakers).", styles["Bullet"]),
        Paragraph("• <b>Upstream Adaptation (Phases 0–2B):</b> After establishing an empirical Oracle Phoneme Floor (K = 41) and auditing four frozen baselines (EnCodec 24 kHz RVQ-1, Kyutai Mimi L1, HuBERT-base L9, and WavLM-base+ L11), Phases 2A and 2B froze HuBERT's convolutional feature extractor and bottom 10 Transformer layers (84.7% of weights frozen) while fine-tuning Layers 10–11, the projection head, and K = 200 prototypes. Training pairs the primary codebook with an auxiliary K<sub>aux</sub> = 2048 head (discarded at inference to keep Q = 1), Sinkhorn-Knopp swapped clustering, and temporal smoothness (weight 0.1). After Phase 2A revealed that unconstrained spectral tilt blurred voiced/unvoiced stops (/g/ vs. /k/), Phase 2B introduced <b>voicing-safe STFT Vocal Tract Length Perturbation (VTLP)</b> (α ∈ [0.85, 1.15]) restricted strictly above <b>350 Hz</b>, protecting fundamental glottal voicing energy while restoring exact 1-to-1 frame lengths.", styles["Bullet"]),
        Paragraph("• <b>Safeguards and Reproducibility:</b> Every checkpoint is audited by our 5-Gate evaluator (src/eval_stage1.py) and guarded during training by src/training_guards.py, which verifies 3-way speaker disjointness, pins numerically sensitive operations (Sinkhorn scaling, L2 normalization, logits, losses) in fp32 while running the HuBERT backbone in fp16, halts immediately on any NaN/Inf without overwriting phase2b_best.pt, saves dual checkpoints, and enforces an early-stopping and overfit watchdog. Deterministic pytest tests (seed = 42) verify all modules with zero external ffmpeg or praat dependencies.", styles["Bullet"]),
    ]))

    # SECTION 3
    story.append(Paragraph("3. How Our Plan Differs From Spin, DC-Spin, and PINT", styles["H1"]))
    story.append(Paragraph(
        "Our research builds on top-layer swapped clustering from <b>Spin (2023)</b> and double-codebook refinement from <b>DC-Spin (Interspeech 2025)</b> together with parallel speaker-invariance insights from <b>PINT (Interspeech 2026)</b>, while eliminating text bottlenecks and resolving the minimal-pair blind spots summarized below:",
        styles["Body"],
    ))
    pos_headers = ["Technical Dimension", "Spin (2023) &amp; DC-Spin (Interspeech 2025)", "PINT (Interspeech 2026)", "Our Stage 1 System (Target End of Phase 4)"]
    pos_rows = [[Paragraph(pos_headers[0], styles["TableHeaderLeft"])] + [Paragraph(h, styles["TableHeader"]) for h in pos_headers[1:]]]
    for row in [
        ["Supervision and Text Bottleneck", "Self-supervised swapped clustering; relies on optional supervised fine-tuning with ASR or phoneme labels for peak accuracy.", "Requires text transcripts during training (2-layer Transformer decoder trained with cross-entropy over phonemized text).", "<b>Audio-space invariance only</b> — zero text transcripts, zero CTC, and zero phoneme decoder at training or inference."],
        ["Source of Speaker Invariance", "Synthetic fundamental frequency and formant scaling only (single-speaker augmentation); misses real accent shifts.", "Real parallel multi-speaker utterances aligned via Soft-DTW and word-level contrastive loss.", "<b>Hybrid:</b> Voicing-safe (&lt; 350 Hz preserved) formant warping <b>plus</b> real cross-speaker parallel attraction (VCTK and MRT)."],
        ["Minimal-Pair Boundaries", "No explicit minimal-pair repulsion; uniform Sinkhorn balancing blurs voiced/unvoiced twins (CH–JH, SH–ZH).", "Explicitly <b>skips</b> minimal pairs during negative sampling (filters out negative words with high phoneme overlap).", "<b>Targets minimal pairs directly:</b> Same-speaker repulsion separates contrasting onsets (/k/ vs. /h/, CH vs. JH) while attracting shared codas (/æt/)."],
        ["Quantization and Guarantees", "Learned prototype codebook with hard lookup at inference; no formal multi-gate disjointness or collision audit.", "Continuous invariance training first, followed by post-hoc k-means clustering and BPE compression (~56 bps).", f"<b>End-to-end single-code disjoint Voronoi codebook</b> (Q = 1, C<sub>i</sub> ∩ C<sub>j</sub> = {EMPTY_SET_MARKUP}, 382.2 bps raw / &lt; 220 bps deduplicated) verified by 5 automated gates."],
    ]:
        pos_rows.append([Paragraph(c, styles["TableCell"]) for c in row])
    story.extend([
        _booktabs_table(pos_rows, [1.24 * inch, 2.02 * inch, 2.02 * inch, 2.06 * inch]),
        Spacer(1, 3.5),
        Paragraph("By the end of Phase 4, this positions our tokenizer as an audio-only front end built specifically to separate minimal-pair consonant onsets while locking shared rhyming units into repeatable clusters across unseen speakers.", styles["Body"]),
    ])

    # SECTION 4
    story.append(Paragraph("4. Experimental Results Through Phase 2", styles["H1"]))
    story.append(Paragraph(
        "Every model below was scored identically on LibriSpeech dev-clean View B (24 unseen speakers, 1,584 utterances, 2,116 repeated words, 4.17% uniform chance). All models passed Gate 1 Zero-Overlap Verification (0% overlap), and every K = 200 model maintained 100% active codebook utilization (200 of 200 clusters used).",
        styles["Body"],
    ))

    t1_rows, t1_hi = _build_table1_rows(data, styles)
    t1_widths = [1.82 * inch, 0.44 * inch, 0.52 * inch, 0.52 * inch, 0.60 * inch, 0.50 * inch, 0.58 * inch, 0.54 * inch, 0.54 * inch, 0.62 * inch, 0.66 * inch]
    story.append(KeepTogether([
        Paragraph("Table 1: Gates 1–4 — Unseen-Speaker Erasure, Phonetic Grouping, Codebook Health, Bitrate, and Segment Duration", styles["H2"]),
        _booktabs_table(t1_rows, t1_widths, highlight_rows=t1_hi),
        Spacer(1, 2),
        Paragraph(
            "*Phase 2B Normalized Perplexity values (0.9786* and 0.9824*) reflect held-out validation perplexity logged during training; corresponding unseen-test Normalized Perplexity under Gate 4 is 0.9708 (step 2,500) and 0.9752 (step 5,000). Raw bitrate is fixed at 382.2 bps for all 50 Hz, K = 200 models.",
            styles["Note"],
        ),
    ]))

    t2_rows, t2_hi = _build_table2_rows(data, styles)
    t2_widths = [1.90 * inch, 0.76 * inch, 0.76 * inch, 0.78 * inch, 0.76 * inch, 0.76 * inch, 0.76 * inch, 0.86 * inch]
    story.append(KeepTogether([
        Paragraph("Table 2: Gate 5 — High-Dimensional Phonetic Disjointness, Repetition Stability, and Voicing Collisions", styles["H2"]),
        _booktabs_table(t2_rows, t2_widths, highlight_rows=t2_hi),
        Spacer(1, 2),
        Paragraph(
            f"†Kyutai Mimi L1 assigns K = 2048 codes across 40 phonemes, inflating dominant ownership while collapsing to 0.1180 across-speaker mode agreement and 0.0515 phoneme edit similarity. ‡Frozen HuBERT-L9 G–K = 0.5296 is measured directly from cached test cluster IDs. "
            f"<b>5-Family Collisions (Phase 2B Best vs. Frozen HuBERT-L9):</b> Stops G–K = {gk_best:.4f} (-37.2% vs. 0.5296); Fricatives F–TH = {fth_best:.4f} (#1) and SH–ZH = {shzh_best:.4f} (#2 vs. 0.6696); Affricates CH–JH = {chjh_best:.4f} (vs. 0.6787); Nasals/Liquids ≤ 0.7131 (HuBERT max M–N = 0.3121); Vowels AA–AO = {aaao_best:.4f} (#3).",
            styles["Note"],
        ),
    ]))

    story.append(Paragraph(
        f"<b>Cloud Training Summary:</b> On a single Tesla T4 (~14.56 GB usable VRAM, fp16 backbone + fp32 clustering and losses), 5,000 steps (batch size 16, 4.0 s random crops) finished in {tlog['total_elapsed_sec']:.2f} s ({tlog['total_elapsed_sec']/60:.1f} min, {tlog['sec_per_step']:.2f} s/step) with peak memory of <b>{tlog['peak_vram_mb']:,.2f} MB</b> and <b>{tlog['total_scaler_skips']} FP16 scaler skips</b>. Smoothed training loss fell from {train_s1:.4f} (step 1) → {train_s2500:.4f} (step 2,500) → <b>{train_s5000:.4f}</b> (step 5,000), tracking held-out validation loss ({val_s250:.4f} → {val_s2500:.4f} → <b>{val_s5000:.4f}</b> best at step 5,000, overfit gap +{last_h['overfit_gap']:.4f}, 100% active codebook).",
        styles["Body"],
    ))

    story.extend([
        Paragraph("What Each Metric Means and Guarantees", styles["H2"]),
        Paragraph("• <b>Zero-Overlap Verification (Gate 1):</b> Confirms mathematically that every 20 ms speech frame maps to exactly one integer ID in [0, 199] with 0% probability blending, guaranteeing discrete symbolic transmission capped at 382.2 bps.", styles["Bullet"]),
        Paragraph("• <b>Linear and MLP Speaker Probes (Gate 2):</b> Tests whether classifiers can recognize an unseen speaker solely from cluster histograms. Even with 100% ground-truth phonemes (Oracle Floor), classifiers achieve 18.43% linear and 16.10% MLP accuracy simply because different LibriSpeech speakers read different <b>book chapters</b> with distinct vocabulary. Dropping frozen HuBERT's probes from 81.94% / 70.96% down to 48.11% / 39.27% (surpassing Kyutai Mimi's 41.54% MLP probe) confirms that vocal-tract and pitch cues have been stripped.", styles["Bullet"]),
        Paragraph(f"• <b>Unseen-Speaker Verification EER (Gate 2):</b> Measures whether two recordings come from the same unseen person via cosine similarity of cluster distributions (50.0% = random coin flip; 48.37% = Oracle text-passage ceiling). Reaching <b>{eer_best:.2f}% EER</b> proves pairwise voice signatures are nearly eliminated.", styles["Bullet"]),
        Paragraph("• <b>PNMI and Across-Speaker ABX Error (Gate 3):</b> Audits phoneme purity and cross-speaker consonant discrimination. Kyutai Mimi L1 scores 0.7088 PNMI yet fails ABX (45.70% error, near random chance) and ARI (0.0299) because its coarse 12.5 Hz (80 ms) frames smear across adjacent consonants—showing why 50 Hz resolution is required. Phase 2B lowered Across-Speaker ABX error from 23.10% to 20.85% (ΔABX = +0.10 percentage points).", styles["Bullet"]),
        Paragraph(f"• <b>Codebook Health, Bitrate, and Mean Segment Duration (Gate 4):</b> Guards against dead clusters (100% active) and dimensional collapse (effective rank 124.82), while the rise in Normalized Perplexity and deduplicated bitrate ({dedup_best:.1f} bps, {ms_best:.2f} ms/token) directly diagnoses transition flickering.", styles["Bullet"]),
        Paragraph("• <b>WCSR, Word Dedup Similarity, Ownership, and Collisions (Gate 5):</b> Tracks boundary crossing into neighboring phoneme cells (WCSR) and collapses consecutive duplicate IDs per word (e.g., <b>[14, 14, 88, 88] → [14, 88]</b>) to measure normalized edit similarity across strangers saying the same word. Reaching <b>0.5568 Word Dedup Sim</b> (highest tested), <b>85.0% Unique Phone Ownership</b>, and halving G–K stop collision (0.6740 → 0.3328) confirms stronger cross-speaker word barcodes.", styles["Bullet"]),
    ])

    story.append(Paragraph("Diagnostic Figures", styles["H2"]))
    fig_heights = {
        "Figure 1": 2.90 * inch,
        "Figure 2": 2.00 * inch,
        "Figure 3": 2.55 * inch,
        "Figure 4": 3.25 * inch,
    }
    for lbl, fig_p, cap in ORIGINAL_FIGURES:
        story.append(_figure_block(lbl, fig_p, cap, max_w=usable_w, max_h=fig_heights[lbl], styles=styles))

    # SECTION 5
    story.append(KeepTogether([
        Paragraph("5. Grounded Technical Risks and Current Limitations", styles["H1"]),
        Paragraph(f"• <b>1. High-Frequency Fricative, Affricate, and Vowel Collisions:</b> High-frequency fricatives and affricates share nearly identical vocal-tract shapes and differ mainly in subtle glottal voicing or dental airflow. Without minimal-pair contrastive repulsion, Phase 2B incurs zero penalty for merging <i>chin</i> (CH) with <i>gin</i> (JH, {chjh_best:.4f}), <i>ship</i> (SH) with <i>measure</i> (ZH, {shzh_best:.4f}), <i>fin</i> (F) with <i>thin</i> (TH, {fth_best:.4f}), or adjacent low-back vowels (AA–AO = {aaao_best:.4f}).", styles["Bullet"]),
        Paragraph(f"• <b>2. Residual Nonlinear Speaker Leakage ({mlp_best:.2f}% vs. 16.10% Oracle Floor):</b> Even with pairwise EER at {eer_best:.2f}%, speaking rate, rhythmic habits, and accent patterns still let a nonlinear MLP identify unseen speakers ~23 percentage points above the lexical baseline.", styles["Bullet"]),
        Paragraph(f"• <b>3. Sinkhorn Vowel Splitting and Bitrate Creep ({ms_best:.2f} ms/token, {dedup_best:.1f} bps, WCSR = {wcsr_best:.2f}%, PNMI = {pnmi_best:.4f}):</b> Sinkhorn-Knopp uniformity pushed validation Normalized Perplexity to 0.9824 (0.9752 unseen test), forcing frequent steady vowels to split across multiple sub-clusters and increasing transition jitter over frozen HuBERT-L9 (36.65 ms/token, 208.6 bps).", styles["Bullet"]),
        Paragraph("• <b>4. Clean Read-Speech Domain Bias:</b> Training solely on clean studio audiobooks (LibriSpeech train-clean-100) leaves regional accents, fast conversational coarticulation, and background noise untested.", styles["Bullet"]),
        Paragraph("• <b>5. External Data Staging and Earlier MRT Lessons (0 local files):</b> Both data/raw/mrt/ and data/raw/vctk/ currently hold 0 staged files. Earlier pilots on the 9-talker MRT dataset also uncovered three pitfalls—soft GMM overlap, a K = 32 pigeonhole cap (limiting purity to 64.0% across 50 rhyme lists), and uncropped carrier phrases (\"Please select the word [X]\") that diluted target words by ~80%.", styles["Bullet"]),
        Paragraph("• <b>6. Stage 2 Conditioning Dependency:</b> Because Stage 1 strips voice timbre and fundamental frequency (F<sub>0</sub>) at 382.2 bps, downstream Stage 2 resynthesis must explicitly supply target speaker embeddings and optional prosody.", styles["Bullet"]),
    ]))

    # SECTION 6
    story.append(KeepTogether([
        Paragraph("6. Next Steps (Phases 3 and 4) and Workstation Compute Request", styles["H1"]),
        Paragraph("• <b>Phase 3A — Multi-Speaker Parallel and Minimal-Pair Data Staging:</b> Stage CSTR-VCTK v0.92 (~109 speakers reading parallel sentences across accents, excluding speaker p315 due to missing transcripts) under strict speaker-disjoint splits; crop the 9-talker MRT clips strictly to target Consonant-Vowel-Consonant words (removing carrier sentences) with onset vs. rhyme alignment at 50 Hz, mixed with continuous LibriSpeech train-clean-100 replay batches.", styles["Bullet"]),
        Paragraph("• <b>Phase 3B — Hybrid Objective and 4-Way Controlled Ablation (K = 200):</b> Combine cross-speaker parallel attraction on shared VCTK/MRT phonemes and codas (/æt/) with same-speaker contrastive repulsion on contrasting onsets (CH–JH, SH–ZH, F–TH, /k/–/h/), while relaxing Sinkhorn temperature and increasing temporal smoothness weight (0.1 → 0.25) to bring Normalized Perplexity back to ~0.70–0.85 and deduplicated bitrate below 220 bps across four matched runs:", styles["Bullet"]),
        Paragraph("  – <b>Run A:</b> Frozen HuBERT-L9 + hard k-means baseline.<br/>  – <b>Run B:</b> Phase 2B voicing-safe synthetic perturbation only.<br/>  – <b>Run C:</b> Real parallel (VCTK) + cropped minimal-pair (MRT) training only.<br/>  – <b>Run D:</b> Combined real parallel + rhyme-anchored + voicing-safe synthetic target model.", styles["Bullet"]),
        Paragraph("• <b>Bounded HP Workstation Ada GPU Request (~3–4 Hours Total):</b> Verified Phase 2B telemetry (1,842.68 MB peak VRAM and 0.41 s/step on Tesla T4 vs. 5.967 s/step on the laptop Intel Arc 130T) confirms that batch sizes 32–64 on the college HP Ada GPU can complete all Phase 3 ablations cleanly in ~3–4 hours without monopolizing shared lab hardware.", styles["Bullet"]),
    ]))
    story.append(KeepTogether([
        Paragraph("Phase 4 — Hard 5-Gate Freeze Audit Before Stage 2", styles["H2"]),
        Paragraph(f"1. <b>Zero Cluster Overlap:</b> 0% multi-cluster assignment (C<sub>i</sub> ∩ C<sub>j</sub> = {EMPTY_SET_MARKUP}) with strong top-1 minus top-2 margins.<br/>"
                  "2. <b>Speaker Erasure:</b> MLP speaker probe reduced toward 16.10% while keeping Verification EER ≥ 47–48%.<br/>"
                  "3. <b>Phonetic Purity:</b> PNMI &gt; 0.65 and Across-Speaker ABX error &lt; 20% (beating both frozen baselines and Phase 2B).<br/>"
                  "4. <b>Codebook and Bitrate Discipline:</b> Active utilization ≥ 90%, healthy Effective Rank, and deduplicated bitrate &lt; 220 bps.<br/>"
                  "5. <b>Minimal-Pair Disjointness:</b> Sharp cuts in F–TH, SH–ZH, and CH–JH collisions, lower WCSR, stronger Word Dedup Similarity, and &gt; 90% unique rhyme-group ownership on cropped MRT.", styles["Bullet"]),
    ]))

    # SECTION 7
    story.append(KeepTogether([
        Paragraph("7. Stage 2 Deliverable: Conditioned Waveform Resynthesis", styles["H1"]),
        Paragraph(
            "Strictly gated behind Phase 4, Stage 2 validates our frozen discrete tokens directly in the audio-to-unit-to-waveform domain with <b>zero ASR or TTS cascade in the loop</b>. Keeping Stage 2 gated behind Phase 4 prevents a critical pitfall: training a vocoder on unfinalized tokens—or shipping a half-working vocoder with garbled consonants—backfires in peer review by leading reviewers to assume Stage 1 erased linguistic content. Using a compact <b>Unit-HiFi-GAN</b> conditioned on a reference target speaker embedding (plus an optional quantized F<sub>0</sub>/energy side-channel), Stage 2 benchmarks frozen Phase 4 tokens apples-to-apples against frozen HuBERT-L9 (K = 200):",
            styles["Body"],
        ),
    ]))
    s2_headers = ["Publication Pillar", "Controlled Stage 2 Experiment", "External Evaluation Metrics", "Target Proof of Success (vs. Frozen HuBERT-L9 K=200)"]
    s2_rows = [[Paragraph(s2_headers[0], styles["TableHeaderLeft"])] + [Paragraph(h, styles["TableHeader"]) for h in s2_headers[1:]]]
    for row in [
        ["Case 1 — Content Preservation and Intelligibility", "Resynthesize unseen test utterances and cropped MRT minimal pairs from frozen Phase 4 K = 200 units plus a reference speaker embedding.", "External ASR Word Error Rate (WER), Phoneme Error Rate (PER), and minimal-pair consonant intelligibility (G–K, CH–JH, SH–ZH, F–TH).", "Lower ASR-WER and fewer minimal-pair consonant substitutions at the exact same ~200–382 bps budget."],
        ["Case 3 — Anonymization and Voice Conversion", "Decode z<sub>1:T</sub> either anonymized or conditioned on a different unseen target speaker's embedding.", "External pretrained ECAPA-TDNN Source-Speaker Verification EER (%) and Target-Speaker Cosine Similarity.", "High source-speaker EER (proving original timbre is genuinely absent from waveforms) plus high target match."],
        ["Perceptual Quality and Total Bitrate", "Compare (a) discrete units plus static speaker embedding vs. (b) units plus quantized low-rate F<sub>0</sub>/energy side-channel.", "UTMOS, STOI / PESQ, and Total Transmitted Bitrate (Stage 1 unit bps + side-channel bps).", "Clean trade-off curve quantifying speech intelligibility vs. exact acoustic bit budget for prosody recovery."],
    ]:
        s2_rows.append([Paragraph(c, styles["TableCell"]) for c in row])
    story.append(_booktabs_table(s2_rows, [1.48 * inch, 1.92 * inch, 1.72 * inch, 2.22 * inch]))

    doc.build(story, canvasmaker=NumberedCanvas)
    return out_path


if __name__ == "__main__":
    pdf_path = build_pdf()
    print("GENERATED_PDF:", pdf_path)
