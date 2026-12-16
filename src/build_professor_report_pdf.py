"""Compile pure Black-and-White academic report PDF embedding 4 unmodified full-color figures.

Strict Monochrome Document Chrome (zero blue, zero non-gray colors):
- Primary black / heavy booktabs rules: #000000
- Body text (DejaVuSerif 9.2pt): #1A1A1A
- Secondary text / captions / running chrome: #555555
- Hairlines / borders: #BDBDBD
- Subtle highlight / callout / header fills: #F2F2F2 / #F5F5F5 / #FAFAFA on #FFFFFF

Embeds ONLY the 4 original full-color PNGs untouched at natural aspect ratios:
  fig2_dual_contingency_heatmaps.png, fig7_phase2b_training_curves.png,
  fig8_phase2b_frontier_progression.png, fig9_phase2b_before_vs_after_pca_tsne.png
Output: Docs/Stage1_Research_Progress_Report_Workstation_Pitch.pdf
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
    ("Figure 1", ROOT_DIR / "outputs" / "phase1" / "figures" / "fig2_dual_contingency_heatmaps.png", "Conditional phone purity vs. speaker concentration across EnCodec, HuBERT-L9, and Kyutai Mimi."),
    ("Figure 2", ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig7_phase2b_training_curves.png", "Training convergence, codebook utilization, perplexity, and zero skipped updates across 5,000 steps."),
    ("Figure 3", ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig8_phase2b_frontier_progression.png", "Phonetic purity vs. unseen-speaker leakage trajectory across frozen baselines, Phase 2A, and Phase 2B."),
    ("Figure 4", ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig9_phase2b_before_vs_after_pca_tsne.png", "Qualitative 2D projection on 3,600 identical frames comparing frozen HuBERT-L9 against Phase 2B Best."),
]

# Strictly Neutral Monochrome Grayscale Palette (100% R == G == B; ZERO Blue, ZERO Chromatic Color)
PURE_BLACK = colors.HexColor("#000000")
NEAR_BLACK = colors.HexColor("#1A1A1A")
DARK_GRAY = colors.HexColor("#555555")
BORDER_GRAY = colors.HexColor("#BDBDBD")
SUBTLE_BG = colors.HexColor("#F2F2F2")
HEADER_BG = colors.HexColor("#EDEDED")
ALT_GRAY = colors.HexColor("#FAFAFA")
PURE_WHITE = colors.HexColor("#FFFFFF")

EMPTY_SET_MARKUP = '<font name="DejaVu">∅</font>'


class NumberedCanvas(canvas.Canvas):
    """Two-pass ReportLab canvas rendering monochrome running header and Page X of Y footer."""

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
            self.setStrokeColor(BORDER_GRAY)
            self.setLineWidth(0.5)
            self.line(0.54 * inch, height - 0.42 * inch, width - 0.54 * inch, height - 0.42 * inch)
            self.setFont("DejaVuSerif", 7.2)
            self.setFillColor(DARK_GRAY)
            self.drawString(0.54 * inch, height - 0.36 * inch, "Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Resynthesis Roadmap (Stage 2)")
            self.drawRightString(width - 0.54 * inch, height - 0.36 * inch, "Progress Report")

        self.setStrokeColor(BORDER_GRAY)
        self.setLineWidth(0.5)
        self.line(0.54 * inch, 0.44 * inch, width - 0.54 * inch, 0.44 * inch)
        self.setFont("DejaVuSerif", 7.2)
        self.setFillColor(DARK_GRAY)
        self.drawString(0.54 * inch, 0.30 * inch, "Offline Evaluation: LibriSpeech dev-clean View B (24 Unseen Speakers, seed = 42)")
        self.drawRightString(width - 0.54 * inch, 0.30 * inch, f"Page {page_num} of {page_count}")
        self.restoreState()


def _register_fonts() -> None:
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
            fontSize=13.5, leading=16.8, textColor=PURE_BLACK, alignment=TA_LEFT, spaceAfter=2.5,
        ),
        "HeaderSub": ParagraphStyle(
            "HeaderSub", parent=base["Normal"], fontName="DejaVuSerif-Italic",
            fontSize=8.4, leading=11.0, textColor=DARK_GRAY, alignment=TA_LEFT,
        ),
        "H1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="DejaVu-Bold",
            fontSize=10.6, leading=13.4, textColor=PURE_BLACK, spaceBefore=8.0, spaceAfter=2.8,
        ),
        "H2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="DejaVu-Bold",
            fontSize=9.1, leading=11.8, textColor=NEAR_BLACK, spaceBefore=5.5, spaceAfter=2.0,
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=9.2, leading=11.8, textColor=NEAR_BLACK, spaceAfter=2.6,
        ),
        "Bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=9.1, leading=11.6, leftIndent=11, firstLineIndent=-7,
            textColor=NEAR_BLACK, spaceAfter=1.9,
        ),
        "SubBullet": ParagraphStyle(
            "SubBullet", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=8.9, leading=11.3, leftIndent=22, firstLineIndent=-9,
            textColor=NEAR_BLACK, spaceAfter=1.5,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=9.2, leading=11.8, textColor=PURE_BLACK, spaceAfter=2.0,
        ),
        "CalloutBody": ParagraphStyle(
            "CalloutBody", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=8.8, leading=11.8, textColor=NEAR_BLACK, spaceAfter=1.8,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=6.8, leading=8.4, textColor=PURE_BLACK, alignment=TA_CENTER,
        ),
        "TableHeaderLeft": ParagraphStyle(
            "TableHeaderLeft", parent=base["Normal"], fontName="DejaVu-Bold",
            fontSize=6.8, leading=8.4, textColor=PURE_BLACK, alignment=TA_LEFT,
        ),
        "TableCell": ParagraphStyle(
            "TableCell", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=6.9, leading=9.0, textColor=NEAR_BLACK, alignment=TA_LEFT,
        ),
        "TableCellCenter": ParagraphStyle(
            "TableCellCenter", parent=base["Normal"], fontName="DejaVuSerif",
            fontSize=6.8, leading=8.8, textColor=NEAR_BLACK, alignment=TA_CENTER,
        ),
        "Caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="DejaVuSerif-Italic",
            fontSize=7.8, leading=10.4, textColor=DARK_GRAY, alignment=TA_CENTER, spaceBefore=2.0, spaceAfter=4.5,
        ),
        "Note": ParagraphStyle(
            "Note", parent=base["Normal"], fontName="DejaVuSerif-Italic",
            fontSize=7.5, leading=10.0, textColor=DARK_GRAY, spaceAfter=3.5,
        ),
    }


def _booktabs_table(data: list[list[Any]], col_widths: list[float], highlight_rows: dict[int, colors.Color] | None = None) -> Table:
    """Classic monochrome academic booktabs table with zero vertical lines."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.2, PURE_BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, PURE_BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 1.2, PURE_BLACK),
        ("TOPPADDING", (0, 0), (-1, -1), 3.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.1),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.4),
    ]
    for r_idx in range(1, len(data)):
        bg = highlight_rows.get(r_idx) if highlight_rows else None
        if bg is None:
            bg = ALT_GRAY if r_idx % 2 == 0 else PURE_WHITE
        style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))
        if r_idx < len(data) - 1:
            style_cmds.append(("LINEBELOW", (0, r_idx), (-1, r_idx), 0.35, BORDER_GRAY))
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
    return KeepTogether([Spacer(1, 3), img, cap_p])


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
        ("Oracle Phoneme Floor (K=41)", "Oracle Phoneme Floor", SUBTLE_BG),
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
        ("Phase 2B Best (5,000 steps, 236 speakers)", data["p2b_best"]["stage1_metrics"], f"{h_step[5000]['val_norm_perplexity']:.4f}*", dur_by_name["Phase 2B Best (step 5000)"], SUBTLE_BG),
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
        ("Oracle Phoneme Floor (K=41)", "Oracle Phoneme Floor", "0.0000", "0.0000", "0.0000", "None (0.0000)", SUBTLE_BG, ""),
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
        ("Phase 2B Best (5,000 steps, 236 speakers)", data["p2b_best"], SUBTLE_BG),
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

    usable_w = letter[0] - 1.00 * inch  # 7.50 in

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.50 * inch,
        rightMargin=0.50 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.48 * inch,
        title="Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Conditioned Resynthesis Roadmap (Stage 2)",
        author="Disjoint Phonetic Tokenization Research Project",
    )

    story: list[Any] = []
    tlog = data["tlog"]
    last_h = data["health"][-1]
    diag = data["diag"]
    bm = data["p2b_best"]["stage1_metrics"]

    eer_best = bm["gate2_speaker_erasure"]["verification_eer_pct"]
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

    # Pure Black-and-White Academic Header Block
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
        ("BACKGROUND", (0, 0), (-1, -1), PURE_WHITE),
        ("LINEABOVE", (0, 0), (-1, 0), 1.5, PURE_BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.7, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.extend([header_block, Spacer(1, 5)])

    # Concise Monochrome Executive Summary Box (#F2F2F2 background, 0.5pt #BDBDBD border, no color)
    callout = Table(
        [
            [Paragraph("Executive Summary and Bounded Workstation Compute Request", styles["CalloutTitle"])],
            [Paragraph(
                f"Phase 2B fine-tuned the top two layers of HuBERT-base on LibriSpeech train-clean-100 using one Tesla T4 (34.2 min, <b>{tlog['peak_vram_mb']:,.2f} MB</b> peak GPU memory, {tlog['total_scaler_skips']} skipped half-precision updates), lifting unseen-speaker Verification Equal Error Rate (EER) from 39.49% to <b>{eer_best:.2f}%</b> (within 0.18 percentage points of the 48.37% Oracle Floor), cutting nonlinear speaker probe accuracy by 31.69 percentage points, and halving voiced-stop G–K collision relative to Phase 2A (0.6740 → <b>{gk_best:.4f}</b>).",
                styles["CalloutBody"],
            )],
            [Paragraph(
                "Remaining fricative and vowel merges, residual nonlinear speaker cues, sub-segment token flickering, and unstaged local MRT and VCTK audio motivate a bounded <b>3–4 hour run</b> on the college HP Workstation Ada GPU for our 4-way Phase 3 ablation (Runs A–D), Phase 4 freeze check, and Stage 2 resynthesis launch.",
                styles["CalloutBody"],
            )],
        ],
        colWidths=[usable_w],
    )
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SUBTLE_BG),
        ("LINEABOVE", (0, 0), (-1, 0), 0.6, BORDER_GRAY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, BORDER_GRAY),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, PURE_BLACK),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (0, 0), 5),
        ("BOTTOMPADDING", (0, -1), (0, -1), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1.5),
    ]))
    story.extend([callout, Spacer(1, 4)])

    # SECTION I
    story.append(KeepTogether([
        Paragraph("I. Stage 1 Goal, Cluster Rules, and Deliverable Output", styles["H1"]),
        Paragraph(
            "Stage 1 builds an audio-only phonetic cluster codebook that turns raw 16 kHz speech waveforms into discrete, speaker-invariant phonetic unit IDs without Automatic Speech Recognition (ASR) text transcripts or waveform reconstruction losses. Two geometric constraints hold in the encoder's high-dimensional latent space (256-D and 768-D, never in flattened 2D plots reserved strictly for visual inspection):",
            styles["Body"],
        ),
        Paragraph(f"• <b>Rule 1 — Strictly Disjoint Assignment (C<sub>i</sub> ∩ C<sub>j</sub> = {EMPTY_SET_MARKUP}, Q = 1):</b> Every 20 ms frame (50 Hz) maps to one integer cluster ID via hard nearest-centroid (argmax) lookup at inference with 0% probability blending.", styles["Bullet"]),
        Paragraph("• <b>Rule 2 — Phonetic and Rhyme-Family Territory Purity:</b> Voronoi boundaries separate contrasting sounds and minimal pairs (such as <i>cat</i> vs. <i>hat</i>, or <i>-at</i> vs. <i>-ick</i>) rather than splitting identical sounds across voices or vocal-tract lengths. Because the K = 200 codebook exceeds the ~41 English base phonemes and 50 Modified Rhyme Test (MRT) rhyme lists, a rhyming unit such as <i>-at</i> (/æ/ + /t/) occupies dedicated clusters never shared with <i>-ick</i> (/ɪ/ + /k/).", styles["Bullet"]),
        Paragraph("• <b>Exact Deliverable:</b> Passing Phase 4 yields a ~57.29 MB adapted module atop frozen HuBERT-base (Transformer Layers 10–11, an L2-normalized 768 → 256 projection head, and K = 200 unit-norm centroids; 14.49M inference-active parameters out of 94.69M total), converting speech into a single integer stream z<sub>1:T</sub> ∈ {0, ..., 199}<sup>T</sup> capped at <b>382.2 bps</b> raw and targeting under 220 bps after deduplication.", styles["Bullet"]),
    ]))

    # SECTION II
    story.append(KeepTogether([
        Paragraph("II. Methodology and Engineering Controls", styles["H1"]),
        Paragraph(
            "Training a neural audio codec from scratch with waveform reconstruction loss entangles voice timbre, pitch, and channel acoustics inside its tokens. Stage 1 instead adapts pretrained self-supervised encoders across progressive milestones under strict three-way speaker separation:",
            styles["Body"],
        ),
    ]))
    story.extend([
        Paragraph("• <b>Locked Evaluation and Training Splits:</b> Models are scored on LibriSpeech dev-clean (40 speakers, 2,703 utterances, 5.39 hours), aligned onto a 50 Hz frame grid using Montreal Forced Aligner timestamps (41 base ARPAbet classes including silence). Under a sex-stratified split (View B, seed = 42), 16 fitting speakers (1,119 utterances) are held apart from <b>24 unseen test speakers</b> (1,584 utterances, 2,116 repeated words, uniform chance floor 4.17%). Phase 2B trains on LibriSpeech train-clean-100 (236 training speakers and 15 validation speakers, sharing zero speakers with dev-clean).", styles["Bullet"]),
        Paragraph("• <b>Upstream Adaptation (Phases 0–2B):</b> We first established an empirical Oracle Phoneme Floor (K = 41) and scored four frozen baselines (EnCodec 24 kHz RVQ-1, Kyutai Mimi L1, HuBERT-base L9, and WavLM-base+ L11). Phases 2A and 2B then froze HuBERT's convolutional front end and bottom 10 Transformer layers (84.7% of parameters frozen) while training Layers 10–11, the projection head, and K = 200 centroids. Training pairs the main codebook with an auxiliary K<sub>aux</sub> = 2048 head (removed at inference to keep Q = 1), Sinkhorn-Knopp swapped clustering, and temporal smoothness (0.1). Because Phase 2A showed that unconstrained spectral tilt blurred voiced and unvoiced stops (/g/ vs. /k/), Phase 2B added voicing-safe STFT Vocal Tract Length Perturbation (VTLP, α ∈ [0.85, 1.15]) strictly above 350 Hz, preserving voicing energy while recovering exact 1-to-1 frame lengths.", styles["Bullet"]),
        Paragraph("• <b>Safeguards and Reproducibility:</b> A unified five-gate evaluation suite scores every checkpoint identically. Training keeps sensitive operations (Sinkhorn scaling, L2 normalization, logits, and losses) in fp32 while running the backbone in fp16. Automatic instability checks halt immediately on non-finite values without overwriting the best checkpoint. Dual snapshots, early stopping, an overfit monitor, and deterministic unit tests (seed = 42, zero ffmpeg or praat dependencies) ensure reproducibility.", styles["Bullet"]),
    ])

    # SECTION III
    story.append(Paragraph("III. How Our Plan Differs From Spin, DC-Spin, and PINT", styles["H1"]))
    story.append(Paragraph(
        "Our design combines top-layer swapped clustering from <b>Spin (2023)</b> and double-codebook training from <b>DC-Spin (Interspeech 2025)</b> with parallel invariance ideas from <b>PINT (Interspeech 2026)</b>, while avoiding text transcripts and resolving minimal-pair blind spots:",
        styles["Body"],
    ))
    pos_headers = ["Technical Dimension", "Spin (2023) &amp; DC-Spin (Interspeech 2025)", "PINT (Interspeech 2026)", "Our Stage 1 System (Target End of Phase 4)"]
    pos_rows = [[Paragraph(pos_headers[0], styles["TableHeaderLeft"])] + [Paragraph(h, styles["TableHeader"]) for h in pos_headers[1:]]]
    for row in [
        ["Supervision and Text Bottleneck", "Self-supervised swapped clustering; relies on optional supervised fine-tuning with ASR or phoneme labels for peak accuracy.", "Requires text transcripts during training (2-layer Transformer decoder trained with cross-entropy over phonemized text).", "<b>Audio-space invariance only</b> — zero text transcripts, zero CTC, and zero phoneme decoder at training or inference."],
        ["Source of Speaker Invariance", "Synthetic fundamental frequency and formant scaling only (single-speaker augmentation); misses real accent shifts.", "Real parallel multi-speaker utterances aligned via Soft-DTW and word-level contrastive loss.", "<b>Hybrid:</b> Voicing-safe (&lt; 350 Hz preserved) formant warping <b>plus</b> real cross-speaker parallel attraction (VCTK and MRT)."],
        ["Minimal-Pair Boundaries", "No explicit minimal-pair repulsion; uniform Sinkhorn balancing blurs voiced/unvoiced twins (CH–JH, SH–ZH).", "Explicitly <b>skips</b> minimal pairs during negative sampling (filters out negative words with high phoneme overlap).", "<b>Targets minimal pairs directly:</b> Same-speaker repulsion separates contrasting onsets (/k/ vs. /h/, CH vs. JH) while attracting shared codas (/æt/)."],
        ["Quantization and Guarantees", "Learned prototype codebook with hard lookup at inference; no formal multi-gate disjointness or collision check.", "Continuous invariance training first, followed by post-hoc k-means clustering and BPE compression (~56 bps).", f"<b>End-to-end single-code disjoint Voronoi codebook</b> (Q = 1, C<sub>i</sub> ∩ C<sub>j</sub> = {EMPTY_SET_MARKUP}, 382.2 bps raw / &lt; 220 bps deduplicated) verified by 5 automated gates."],
    ]:
        pos_rows.append([Paragraph(c, styles["TableCell"]) for c in row])
    story.extend([
        _booktabs_table(pos_rows, [1.24 * inch, 2.04 * inch, 2.04 * inch, 2.10 * inch]),
        Spacer(1, 3),
        Paragraph("At Phase 4 completion, this fills a clear niche as an audio-only tokenizer built to separate minimal-pair onsets while keeping shared rhyming codas consistent across unseen voices.", styles["Body"]),
    ])

    # SECTION IV
    story.append(Paragraph("IV. Experimental Results Through Phase 2", styles["H1"]))
    story.append(Paragraph(
        "Every model was scored identically on the Section II unseen test split. All models passed Gate 1 Zero-Overlap Verification (0% overlap), and every K = 200 model maintained 100% active codebook usage (200 of 200 clusters).",
        styles["Body"],
    ))

    t1_rows, t1_hi = _build_table1_rows(data, styles)
    t1_widths = [1.84 * inch, 0.44 * inch, 0.52 * inch, 0.52 * inch, 0.60 * inch, 0.50 * inch, 0.58 * inch, 0.54 * inch, 0.54 * inch, 0.64 * inch, 0.70 * inch]
    story.append(KeepTogether([
        Paragraph("Table I: Gates 1–4 — Unseen-Speaker Erasure, Phonetic Grouping, Codebook Health, Bitrate, and Segment Duration", styles["H2"]),
        _booktabs_table(t1_rows, t1_widths, highlight_rows=t1_hi),
        Spacer(1, 2),
        Paragraph(
            "*Phase 2B Normalized Perplexity values (0.9786* and 0.9824*) are validation perplexity from training logs; unseen-test Gate 4 perplexity is 0.9708 (step 2,500) and 0.9752 (step 5,000). Raw bitrate is 382.2 bps for all 50 Hz, K = 200 models.",
            styles["Note"],
        ),
    ]))

    t2_rows, t2_hi = _build_table2_rows(data, styles)
    t2_widths = [1.92 * inch, 0.76 * inch, 0.76 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.86 * inch]
    story.append(KeepTogether([
        Paragraph("Table II: Gate 5 — High-Dimensional Phonetic Disjointness, Repetition Stability, and Voicing Collisions", styles["H2"]),
        _booktabs_table(t2_rows, t2_widths, highlight_rows=t2_hi),
        Spacer(1, 2),
        Paragraph(
            f"†Kyutai Mimi L1 assigns K = 2048 codes across 40 phonemes, which inflates dominant ownership yet drops to 0.1180 mode agreement. ‡Frozen HuBERT G–K = 0.5296 comes from cached test cluster assignments. Five-family collisions (Phase 2B Best vs. HuBERT-L9): Stops G–K = {gk_best:.4f} (-37.2% vs. 0.5296); Fricatives F–TH = {fth_best:.4f} (#1) and SH–ZH = {shzh_best:.4f} (#2 vs. 0.6696); Affricates CH–JH = {chjh_best:.4f} (vs. 0.6787); Nasals/Liquids ≤ 0.7131 (HuBERT max M–N = 0.3121); Vowels AA–AO = {aaao_best:.4f} (#3).",
            styles["Note"],
        ),
    ]))

    story.append(Paragraph(
        f"<b>Cloud Training Note:</b> On one Tesla T4 (~14.56 GB VRAM, fp16 backbone plus fp32 clustering and losses), 5,000 steps (batch size 16, 4.0 s crops) ran in <b>{tlog['total_elapsed_sec']:,.2f} s</b> (34.2 min, {tlog['sec_per_step']:.2f} s/step) at <b>{tlog['peak_vram_mb']:,.2f} MB</b> peak memory with 0 FP16 skips. Smoothed training loss fell from {train_s1:.4f} to {train_s2500:.4f} (step 2,500) to <b>{train_s5000:.4f}</b> (step 5,000), matching validation loss ({val_s250:.4f} → {val_s2500:.4f} → <b>{val_s5000:.4f}</b>, overfit gap +{last_h['overfit_gap']:.4f}).",
        styles["Body"],
    ))

    story.extend([
        Paragraph("What Each Gate Measures and Guarantees", styles["H2"]),
        Paragraph("• <b>Zero-Overlap Verification (Gate 1):</b> Confirms mathematically that every 20 ms frame receives one exact cluster ID in [0, 199] (0% overlap), ensuring symbolic coding under 382.2 bps.", styles["Bullet"]),
        Paragraph("• <b>Linear and MLP Speaker Probes (Gate 2):</b> Tests whether classifiers identify unseen speakers from token histograms. Ground-truth phonemes still reach 18.43% linear and 16.10% MLP accuracy because LibriSpeech speakers read different <b>book chapters</b> with distinct vocabulary; lowering probes toward this floor proves timbre removal.", styles["Bullet"]),
        Paragraph("• <b>Unseen-Speaker Verification EER (Gate 2):</b> Evaluates pairwise voice matching via cosine similarity against the Oracle passage limit (50.0% represents a blind guess).", styles["Bullet"]),
        Paragraph("• <b>PNMI and Across-Speaker ABX Error (Gate 3):</b> Tracks phoneme clustering and cross-speaker consonant discrimination. Kyutai Mimi scores well on PNMI (0.7088) yet fails ABX (45.70% error) and ARI (0.0299) because 12.5 Hz (80 ms) frames smear across adjacent consonants, showing why 50 Hz framing is needed.", styles["Bullet"]),
        Paragraph("• <b>Codebook Health, Bitrate, and Segment Duration (Gate 4):</b> Flags dead centroids, low effective rank, and frame-to-frame transition flickering beyond natural phoneme durations.", styles["Bullet"]),
        Paragraph("• <b>WCSR, Word Dedup Similarity, Ownership, and Collisions (Gate 5):</b> Tracks cross-speaker boundary shifts (WCSR) and collapses consecutive duplicate IDs per word (such as <b>[14, 14, 88, 88] → [14, 88]</b>) to measure whether strangers yield matching word sequences.", styles["Bullet"]),
    ])

    story.append(Paragraph("Diagnostic Figures", styles["H2"]))
    # Tuned cleanly for 5 full, well-balanced pages with zero edge clipping
    fig_heights = {
        "Figure 1": 2.02 * inch,
        "Figure 2": 1.38 * inch,
        "Figure 3": 1.82 * inch,
        "Figure 4": 2.18 * inch,
    }
    for lbl, fig_p, cap in ORIGINAL_FIGURES:
        story.append(_figure_block(lbl, fig_p, cap, max_w=usable_w, max_h=fig_heights[lbl], styles=styles))

    # SECTION V
    story.append(KeepTogether([
        Paragraph("V. Grounded Technical Risks and Current Limitations", styles["H1"]),
        Paragraph("1. <b>High-Frequency Fricative, Affricate, and Vowel Collisions:</b> Without minimal-pair repulsion, the encoder receives no penalty for merging <i>chin</i> (CH) with <i>gin</i> (JH), <i>ship</i> (SH) with <i>measure</i> (ZH), <i>fin</i> (F) with <i>thin</i> (TH), or nearby low-back vowels (AA–AO).", styles["Bullet"]),
    ]))
    story.extend([
        Paragraph("2. <b>Residual Nonlinear Speaker Leakage:</b> Speaking cadence, rhythm, and accent still let a nonlinear MLP distinguish unseen speakers above the 16.10% passage limit.", styles["Bullet"]),
        Paragraph("3. <b>Sinkhorn Vowel Splitting and Bitrate Creep:</b> Uniform Sinkhorn balancing raises perplexity near flat uniformity, splitting steady vowels across multiple clusters and increasing transition jitter relative to frozen HuBERT (36.65 ms/token, 208.6 bps).", styles["Bullet"]),
        Paragraph("4. <b>Clean Read-Speech Domain Bias:</b> Training solely on studio audiobooks leaves regional accents, rapid coarticulation, and noisy recordings untested.", styles["Bullet"]),
        Paragraph("5. <b>Unstaged External Data and MRT Pilot Lessons:</b> Local MRT and VCTK directories still contain zero audio files. Earlier pilots on the 9-talker MRT corpus also showed soft GMM overlap, a K = 32 pigeonhole cap (64.0% purity ceiling across 50 lists), and uncropped carrier phrases (\"Please select the word [X]\") that diluted target words by ~80%.", styles["Bullet"]),
        Paragraph("6. <b>Stage 2 Conditioning Dependency:</b> Because Stage 1 strips voice timbre and fundamental frequency (F<sub>0</sub>), downstream synthesis must supply explicit target speaker embeddings and optional prosody.", styles["Bullet"]),
    ])

    # SECTION VI
    story.append(KeepTogether([
        Paragraph("VI. Next Steps (Phases 3 and 4) and Workstation Compute Request", styles["H1"]),
        Paragraph("• <b>Phase 3A — Multi-Speaker Parallel and Minimal-Pair Data Staging:</b> Stage CSTR-VCTK v0.92 (~109 speakers across accents, dropping speaker p315 for missing transcripts) under strict speaker separation. Crop 9-talker MRT recordings strictly to target Consonant-Vowel-Consonant words with onset vs. rhyme alignment at 50 Hz, mixed with continuous LibriSpeech replay batches.", styles["Bullet"]),
    ]))
    story.extend([
        Paragraph("• <b>Phase 3B — Hybrid Objective and 4-Way Controlled Ablation (K = 200):</b> Pair cross-speaker attraction on shared VCTK and MRT phonemes and codas (/æt/) with same-speaker repulsion on contrasting onsets (CH–JH, SH–ZH, F–TH, /k/–/h/). Relax Sinkhorn temperature and raise temporal smoothness (0.1 → 0.25) to bring perplexity toward 0.70–0.85 and deduplicated bitrate below 220 bps:", styles["Bullet"]),
        Paragraph("– <b>Run A:</b> Frozen HuBERT-L9 + hard k-means baseline.", styles["SubBullet"]),
        Paragraph("– <b>Run B:</b> Phase 2B voicing-safe synthetic perturbation only.", styles["SubBullet"]),
        Paragraph("– <b>Run C:</b> Real parallel (VCTK) + cropped minimal-pair (MRT) training only.", styles["SubBullet"]),
        Paragraph("– <b>Run D:</b> Combined real parallel + rhyme-anchored + voicing-safe synthetic target model.", styles["SubBullet"]),
        Paragraph("• <b>Bounded HP Workstation Ada GPU Request (3–4 Hours):</b> Phase 2B needed under 2 GB peak memory and ran at 0.41 s/step on a Tesla T4 (vs. 5.967 s/step on the laptop Intel Arc 130T). Using batch sizes 32–64 on the college HP Ada GPU can complete all Phase 3 ablations cleanly in 3–4 hours.", styles["Bullet"]),
    ])
    story.append(KeepTogether([
        Paragraph("Phase 4 — Hard 5-Gate Freeze Check Before Stage 2", styles["H2"]),
        Paragraph(f"1. <b>Zero Cluster Overlap:</b> 0% multi-cluster assignment (C<sub>i</sub> ∩ C<sub>j</sub> = {EMPTY_SET_MARKUP}) with strong top-1 minus top-2 margins.", styles["SubBullet"]),
        Paragraph("2. <b>Speaker Erasure:</b> MLP speaker probe lowered toward 16.10% while holding verification EER at least 47–48%.", styles["SubBullet"]),
        Paragraph("3. <b>Phonetic Purity:</b> Phonetic purity (PNMI &gt; 0.65) and Across-Speaker ABX error below 20%.", styles["SubBullet"]),
        Paragraph("4. <b>Codebook and Bitrate Discipline:</b> Active codebook usage at least 90%, healthy Effective Rank, and deduplicated bitrate below 220 bps.", styles["SubBullet"]),
        Paragraph("5. <b>Minimal-Pair Disjointness:</b> Sharp drops in F–TH, SH–ZH, and CH–JH collisions, lower WCSR, higher Word Dedup Similarity, and over 90% unique rhyme ownership on cropped MRT.", styles["SubBullet"]),
    ]))

    # SECTION VII
    story.append(KeepTogether([
        Paragraph("VII. Stage 2 Deliverable: Conditioned Waveform Resynthesis", styles["H1"]),
        Paragraph(
            "Strictly gated behind Phase 4, Stage 2 evaluates the frozen discrete units directly in the audio-to-unit-to-waveform domain with <b>zero ASR or TTS cascade in the loop</b>. Keeping Stage 2 behind Phase 4 avoids a serious risk: training a vocoder on unfinalized tokens—or shipping a half-working vocoder with garbled consonants—backfires in peer review by making reviewers suspect Stage 1 erased speech content. A compact <b>Unit-HiFi-GAN</b> conditioned on a target speaker embedding (plus an optional quantized F<sub>0</sub>/energy side-channel) benchmarks Phase 4 tokens apples-to-apples against frozen HuBERT-L9 (K = 200):",
            styles["Body"],
        ),
    ]))
    s2_headers = ["Publication Pillar", "Controlled Stage 2 Experiment", "External Evaluation Metrics", "Target Proof of Success (vs. Frozen HuBERT-L9 K=200)"]
    s2_rows = [[Paragraph(s2_headers[0], styles["TableHeaderLeft"])] + [Paragraph(h, styles["TableHeader"]) for h in s2_headers[1:]]]
    for row in [
        ["Case 1 — Content Preservation and Intelligibility", "Resynthesize unseen test utterances and cropped MRT pairs from frozen Phase 4 K = 200 units plus a reference speaker embedding.", "External ASR Word Error Rate (WER), Phoneme Error Rate (PER), and minimal-pair consonant intelligibility (G–K, CH–JH, SH–ZH, F–TH).", "Lower ASR-WER and fewer minimal-pair consonant substitutions at the same ~200–382 bps budget."],
        ["Case 3 — Anonymization and Voice Conversion", "Decode z<sub>1:T</sub> either anonymized or conditioned on a different unseen target speaker's embedding.", "External pretrained ECAPA-TDNN Source-Speaker Verification EER (%) and Target-Speaker Cosine Similarity.", "High source-speaker EER (proving original timbre is absent from reconstructed audio) plus strong target match."],
        ["Perceptual Quality and Total Bitrate", "Compare (a) discrete units plus static speaker embedding vs. (b) units plus quantized low-rate F<sub>0</sub>/energy side-channel.", "UTMOS, STOI / PESQ, and Total Transmitted Bitrate (Stage 1 unit bps + side-channel bps).", "Clear trade-off curve quantifying intelligibility vs. exact acoustic bit budget for prosody recovery."],
    ]:
        s2_rows.append([Paragraph(c, styles["TableCell"]) for c in row])
    story.append(_booktabs_table(s2_rows, [1.50 * inch, 1.94 * inch, 1.74 * inch, 2.24 * inch]))

    doc.build(story, canvasmaker=NumberedCanvas)
    return out_path


if __name__ == "__main__":
    pdf_path = build_pdf()
    print("GENERATED_PDF:", pdf_path)
