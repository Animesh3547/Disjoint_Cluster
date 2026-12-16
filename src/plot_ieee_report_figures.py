"""Generate 4 publication-grade 300-DPI figures using a strict 2-color IEEE palette.

Strict palette:
- Primary: IEEE Master Blue (#00629B), dark navy (#003B5C / #002855),
  light target tint (#EEF4F8), graduated progression blues (#7FAFD0, #3B87B8).
- Secondary: Charcoal (#1A1A1A), cool grays (#5B6770, #9AA3AA, #A8B0B7, #D9D9D6)
  on pure White (#FFFFFF).

Zero audio re-inference: reads strictly from cached Phase 1/2B JSONs and .npz/.npy caches.
Outputs into: outputs/phase2b/figures_ieee/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT_DIR = Path(__file__).resolve().parents[1]
IEEE_FIG_DIR = ROOT_DIR / "outputs" / "phase2b" / "figures_ieee"

PHASE1_SB_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
PHASE2A_PATH = ROOT_DIR / "outputs" / "phase2" / "spin_pilot_k200_results.json"
PHASE2B_2500_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_ls100_step2500_5gate_results.json"
PHASE2B_BEST_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_ls100_best_5gate_results.json"
HEALTH_PATH = ROOT_DIR / "outputs" / "phase2b" / "health_history.json"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"
FIG9_SAMPLE_CACHE = ROOT_DIR / "outputs" / "phase2b" / "cache" / "fig9_60utt_sample.npz"

# Strict 2-color IEEE palette (IEEE Master Blue + Neutral Charcoal/Cool Grayscale)
IEEE_BLUE = "#00629B"
IEEE_NAVY = "#003B5C"
IEEE_DARK_NAVY = "#002855"
IEEE_MID_BLUE = "#3B87B8"
IEEE_LIGHT_BLUE = "#7FAFD0"
IEEE_TINT = "#EEF4F8"

CHARCOAL = "#1A1A1A"
GRAY_DARK = "#5B6770"
GRAY_GRID = "#9AA3AA"
GRAY_MUTED = "#A8B0B7"
GRAY_BORDER = "#D9D9D6"
GRAY_ALT = "#F7F8FA"

CMAP_IEEE_BLUE = LinearSegmentedColormap.from_list(
    "ieee_blue", ["#FFFFFF", "#D9EAF4", "#7FAFD0", "#00629B", "#002855"]
)
CMAP_IEEE_CHARCOAL = LinearSegmentedColormap.from_list(
    "ieee_charcoal", ["#FFFFFF", "#E5E7EB", "#9AA3AA", "#5B6770", "#1A1A1A"]
)

plt.rcParams.update({
    "text.color": CHARCOAL,
    "axes.labelcolor": CHARCOAL,
    "axes.edgecolor": GRAY_BORDER,
    "xtick.color": GRAY_DARK,
    "ytick.color": GRAY_DARK,
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.6,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def _load_codec_cluster_ids(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz = np.load(npz_path, allow_pickle=False)
    offsets = npz["offsets"]
    spk_per_utt = npz["speaker_ids"]
    spks_flat = np.concatenate([
        np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i]))
        for i in range(len(spk_per_utt))
    ])
    return npz["codes_flat"], npz["phones_flat"], spks_flat


def _load_hubert_cluster_ids(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache = ROOT_DIR / "outputs" / "phase1" / "cache" / "hubert_l9"
    meta = np.load(cache / "view_b_unseen_test_meta.npz", allow_pickle=False)
    ids = np.load(cache / f"view_b_unseen_test_k{k}_ids.npy")
    offsets = meta["offsets"]
    spk_per_utt = meta["speaker_ids"]
    spks_flat = np.concatenate([
        np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i]))
        for i in range(len(spk_per_utt))
    ])
    return ids, meta["phones_flat"], spks_flat


def _build_sorted_contingencies(
    c_ids: np.ndarray,
    p_ids: np.ndarray,
    s_strs: np.ndarray,
    top_n_clusters: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    uniq_c, counts_c = np.unique(c_ids, return_counts=True)
    top_order = np.argsort(-counts_c)[:top_n_clusters]
    sel_c = uniq_c[top_order]
    c_map = {int(c): idx for idx, c in enumerate(sel_c)}

    mask = np.isin(c_ids, sel_c)
    c_sub = np.array([c_map[int(c)] for c in c_ids[mask]], dtype=np.int32)
    p_sub = p_ids[mask]
    _, s_sub = np.unique(s_strs[mask], return_inverse=True)

    n_p = int(p_ids.max()) + 1
    n_s = int(s_sub.max()) + 1
    n_c = len(sel_c)

    cp = np.zeros((n_c, n_p), dtype=np.float64)
    cs = np.zeros((n_c, n_s), dtype=np.float64)
    np.add.at(cp, (c_sub, p_sub), 1.0)
    np.add.at(cs, (c_sub, s_sub), 1.0)

    cp_norm = cp / np.maximum(cp.sum(axis=1, keepdims=True), 1.0)
    cs_norm = cs / np.maximum(cs.sum(axis=1, keepdims=True), 1.0)

    peak_p = np.argmax(cp_norm, axis=1)
    sort_idx = np.argsort(peak_p)
    return cp_norm[sort_idx], cs_norm[sort_idx]


def plot_ieee_fig1_contingency_heatmaps() -> Path:
    """IEEE 2-color contingency heatmaps: P(Phone|Cluster) in IEEE Blue vs P(Speaker|Cluster) in Charcoal."""
    sources: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
        ("EnCodec 24 kHz RVQ-1 (Top 40 Clusters)", _load_codec_cluster_ids(ROOT_DIR / "outputs/phase1/cache/encodec_rvq1/view_b_unseen_test_rvq1.npz")),
        ("Frozen HuBERT-base L9 K=200 (Top 40 Clusters)", _load_hubert_cluster_ids(200)),
        ("Kyutai Mimi L1 (Top 40 Clusters)", _load_codec_cluster_ids(ROOT_DIR / "outputs/phase1/cache/mimi_l1/view_b_unseen_test_mimi_l1.npz")),
    ]

    n_rows = len(sources)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12.8, 3.45 * n_rows))
    for r_idx, (title, (c_ids, p_ids, s_strs)) in enumerate(sources):
        cp_norm, cs_norm = _build_sorted_contingencies(c_ids, p_ids, s_strs, top_n_clusters=40)
        im0 = axes[r_idx, 0].imshow(cp_norm, aspect="auto", cmap=CMAP_IEEE_BLUE, vmin=0.0, vmax=0.6)
        axes[r_idx, 0].set_title(f"{title} — P(Phone | Cluster)")
        axes[r_idx, 0].set_xlabel("Base Phoneme Index (41 classes)")
        axes[r_idx, 0].set_ylabel("Sorted Clusters")
        fig.colorbar(im0, ax=axes[r_idx, 0], fraction=0.035, pad=0.02)

        im1 = axes[r_idx, 1].imshow(cs_norm, aspect="auto", cmap=CMAP_IEEE_CHARCOAL, vmin=0.0, vmax=0.25)
        axes[r_idx, 1].set_title(f"{title} — P(Unseen Speaker | Cluster)")
        axes[r_idx, 1].set_xlabel("Unseen Speaker Index (24 speakers; uniform = 0.042)")
        axes[r_idx, 1].set_ylabel("Sorted Clusters")
        fig.colorbar(im1, ax=axes[r_idx, 1], fraction=0.035, pad=0.02)

    fig.suptitle("Dual Contingency Diagnostics: Phonetic Specialization vs. Speaker Leakage", fontsize=12.0, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = IEEE_FIG_DIR / "fig_ieee_1_contingency_heatmaps.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_ieee_fig2_training_health() -> Path:
    """Strict 2-color IEEE 3-panel Phase 2B 5,000-step cloud training curve plot."""
    health = json.loads(HEALTH_PATH.read_text(encoding="utf-8"))
    steps = [int(r["step"]) for r in health]
    tr_loss = [float(r["train_loss"]) for r in health]
    va_loss = [float(r["val_loss"]) for r in health]
    util_pct = [float(r["val_active_util"]) * 100.0 for r in health]
    norm_ppl = [float(r["val_norm_perplexity"]) for r in health]
    grad_norm = [float(r["grad_norm"]) for r in health]
    skips = [int(r["scaler_skips"]) for r in health]
    best_row = min(health, key=lambda r: float(r["val_loss"]))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4))

    ax1.plot(steps, tr_loss, label="Training Loss", color=CHARCOAL, linewidth=2.0)
    ax1.plot(steps, va_loss, label="Validation Loss", color=IEEE_BLUE, linewidth=2.0, linestyle="--")
    ax1.scatter([best_row["step"]], [best_row["val_loss"]], color=IEEE_NAVY, marker="D", s=55, zorder=5)
    ax1.annotate(
        f"Best @ {best_row['step']}\n({best_row['val_loss']:.3f}, gap +{best_row['overfit_gap']:.4f})",
        xy=(best_row["step"], best_row["val_loss"]),
        xytext=(best_row["step"] - 1900, best_row["val_loss"] + 1.9),
        arrowprops=dict(arrowstyle="->", color=IEEE_NAVY, lw=1.1),
        fontsize=8.2,
        fontweight="bold",
        color=IEEE_NAVY,
    )
    ax1.set_title("A. Swapped Objective Convergence")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("DC-Spin + Temporal Loss")
    ax1.grid(True, linestyle=":", color=GRAY_GRID, alpha=0.55)
    ax1.legend(loc="upper right", fontsize=8.2)

    ax2.plot(steps, util_pct, label="Validation Active Util (%)", color=IEEE_BLUE, linewidth=2.0)
    ax2_r = ax2.twinx()
    ax2_r.plot(steps, norm_ppl, label="Validation Norm Perplexity", color=GRAY_DARK, linewidth=2.0, linestyle="--")
    ax2.set_title("B. Codebook Utilization & Perplexity")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Active Utilization (%)", color=IEEE_BLUE)
    ax2_r.set_ylabel("Normalized Perplexity", color=GRAY_DARK)
    ax2.set_ylim(85, 102)
    ax2_r.set_ylim(0.70, 1.02)
    ax2.grid(True, linestyle=":", color=GRAY_GRID, alpha=0.55)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8.0)

    ax3.plot(steps, grad_norm, label="Gradient Norm (clipped <= 1.0)".replace("<=", "≤"), color=IEEE_BLUE, linewidth=1.9)
    ax3.plot(steps, skips, label=f"FP16 Scaler Skips (total={skips[-1]})", color=GRAY_DARK, linewidth=1.9, linestyle="--")
    ax3.set_title("C. Gradient Norm & FP16 Stability")
    ax3.set_xlabel("Optimizer Step")
    ax3.set_ylabel("L2 Gradient Norm / Skip Count")
    ax3.grid(True, linestyle=":", color=GRAY_GRID, alpha=0.55)
    ax3.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Phase 2B (LibriSpeech train-clean-100, 1x Tesla T4 fp16) — 5,000-Step Training Health", fontsize=12.0, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = IEEE_FIG_DIR / "fig_ieee_2_training_health.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_ieee_fig3_frontier_trajectory() -> Path:
    """Strict 2-color IEEE Purity-vs-Leakage frontier progression with unclipped bottom legend."""
    p1_sb = json.loads(PHASE1_SB_PATH.read_text(encoding="utf-8"))
    p2a = json.loads(PHASE2A_PATH.read_text(encoding="utf-8"))["stage1_metrics"]
    p2b_2500 = json.loads(PHASE2B_2500_PATH.read_text(encoding="utf-8"))["stage1_metrics"]
    p2b_best = json.loads(PHASE2B_BEST_PATH.read_text(encoding="utf-8"))["stage1_metrics"]

    def _pt(label: str, m: dict[str, Any], color: str, marker: str, size: int) -> dict[str, Any]:
        mlp = m["gate2_speaker_erasure"]["mlp_probe_accuracy"] * 100.0
        eer = m["gate2_speaker_erasure"]["verification_eer_pct"]
        pnmi = m["gate3_phonetic_grouping"]["pnmi"]
        return {"label": label, "mlp": mlp, "sep": max(0.0, 1.0 - 2.0 * (eer / 100.0)), "pnmi": pnmi, "color": color, "marker": marker, "size": size}

    bg_points = []
    for r in p1_sb["models"]:
        if r["model"] in {"Oracle Phoneme Floor", "HuBERT-base L9 k-means (K=200)"}:
            continue
        bg_points.append({
            "label": r["model"].replace("HuBERT-base L9 k-means ", "HuBERT ").replace("WavLM-base+ L11 k-means ", "WavLM "),
            "mlp": r["mlp_probe_pct"],
            "sep": max(0.0, 1.0 - 2.0 * (r["verification_eer_pct"] / 100.0)),
            "pnmi": r["pnmi"],
        })

    oracle = next(r for r in p1_sb["models"] if r["model"] == "Oracle Phoneme Floor")
    hub200 = next(r for r in p1_sb["models"] if r["model"] == "HuBERT-base L9 k-means (K=200)")

    # Graduated IEEE Blue + distinct markers
    prog = [
        {"label": "Frozen HuBERT-L9 (K=200)", "mlp": hub200["mlp_probe_pct"], "sep": max(0.0, 1.0 - 2.0 * (hub200["verification_eer_pct"] / 100.0)), "pnmi": hub200["pnmi"], "color": IEEE_LIGHT_BLUE, "marker": "o", "size": 115},
        _pt("Phase 2A Pilot (352 steps)", p2a, IEEE_MID_BLUE, "D", 115),
        _pt("Phase 2B (step 2,500)", p2b_2500, IEEE_BLUE, "^", 125),
        _pt("Phase 2B Best (step 5,000)", p2b_best, IEEE_DARK_NAVY, "*", 250),
    ]

    chance = p1_sb["delta_summary"]["uniform_chance_floor_pct"]
    oracle_mlp = oracle["mlp_probe_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 7.0), sharey=True)

    panel_a_offsets = {
        "EnCodec 24 kHz RVQ-1": (-75, 22),
        "Kyutai Mimi L1": (-28, 28),
        "HuBERT (K=100)": (24, -42),
        "HuBERT (K=500)": (24, 28),
        "WavLM (K=100)": (-85, -52),
        "WavLM (K=200)": (14, -44),
        "WavLM (K=500)": (-10, 38),
        "Frozen HuBERT-L9 (K=200)": (24, -18),
        "Phase 2A Pilot (352 steps)": (-52, 38),
        "Phase 2B (step 2,500)": (-120, -48),
        "Phase 2B Best (step 5,000)": (-132, -22),
    }
    panel_b_offsets = {
        "EnCodec 24 kHz RVQ-1": (12, 12),
        "Kyutai Mimi L1": (58, 24),
        "HuBERT (K=100)": (130, -48),
        "HuBERT (K=500)": (105, 6),
        "WavLM (K=100)": (72, -58),
        "WavLM (K=200)": (125, -8),
        "WavLM (K=500)": (58, 56),
        "Frozen HuBERT-L9 (K=200)": (132, -26),
        "Phase 2A Pilot (352 steps)": (-8, 70),
        "Phase 2B (step 2,500)": (6, -62),
        "Phase 2B Best (step 5,000)": (22, -32),
    }
    leader_gray = dict(arrowstyle="-", color=GRAY_GRID, lw=0.75, shrinkA=0, shrinkB=4)

    for bg in bg_points:
        ax1.scatter(bg["mlp"], bg["pnmi"], c=GRAY_MUTED, s=55, zorder=2, edgecolors=GRAY_DARK, linewidths=0.5)
        ax1.annotate(bg["label"], (bg["mlp"], bg["pnmi"]), xytext=panel_a_offsets.get(bg["label"], (6, 4)), textcoords="offset points", fontsize=7.6, color=GRAY_DARK, arrowprops=leader_gray)
        ax2.scatter(bg["sep"], bg["pnmi"], c=GRAY_MUTED, s=55, zorder=2, edgecolors=GRAY_DARK, linewidths=0.5)
        ax2.annotate(bg["label"], (bg["sep"], bg["pnmi"]), xytext=panel_b_offsets.get(bg["label"], (6, 4)), textcoords="offset points", fontsize=7.6, color=GRAY_DARK, arrowprops=leader_gray)

    oracle_sep = max(0.0, 1.0 - 2.0 * (oracle["verification_eer_pct"] / 100.0))
    ax1.scatter(oracle_mlp, oracle["pnmi"], c=CHARCOAL, marker="*", s=250, zorder=5, label="Oracle Phoneme Floor")
    ax1.annotate("Oracle Phoneme Floor", (oracle_mlp, oracle["pnmi"]), xytext=(10, -3), textcoords="offset points", fontsize=8.3, fontweight="bold", color=CHARCOAL)
    ax2.scatter(oracle_sep, oracle["pnmi"], c=CHARCOAL, marker="*", s=250, zorder=5, label="Oracle Phoneme Floor")
    ax2.annotate("Oracle Phoneme Floor", (oracle_sep, oracle["pnmi"]), xytext=(10, -3), textcoords="offset points", fontsize=8.3, fontweight="bold", color=CHARCOAL)

    for i, pt in enumerate(prog):
        ax1.scatter(pt["mlp"], pt["pnmi"], c=pt["color"], marker=pt["marker"], s=pt["size"], zorder=5, edgecolors=CHARCOAL, linewidths=0.6, label=pt["label"])
        ax2.scatter(pt["sep"], pt["pnmi"], c=pt["color"], marker=pt["marker"], s=pt["size"], zorder=5, edgecolors=CHARCOAL, linewidths=0.6, label=pt["label"])
        ax1.annotate(pt["label"], (pt["mlp"], pt["pnmi"]), xytext=panel_a_offsets[pt["label"]], textcoords="offset points", fontsize=8.1, fontweight="bold" if i == 3 else "normal", color=CHARCOAL, arrowprops=dict(arrowstyle="-", color=pt["color"], lw=0.9, shrinkA=0, shrinkB=5))
        ax2.annotate(pt["label"], (pt["sep"], pt["pnmi"]), xytext=panel_b_offsets[pt["label"]], textcoords="offset points", fontsize=8.1, fontweight="bold" if i == 3 else "normal", color=CHARCOAL, arrowprops=dict(arrowstyle="-", color=pt["color"], lw=0.9, shrinkA=0, shrinkB=5))
        if i + 1 < len(prog):
            nxt = prog[i + 1]
            ax1.annotate("", xy=(nxt["mlp"], nxt["pnmi"]), xytext=(pt["mlp"], pt["pnmi"]), arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=1.7, shrinkA=6, shrinkB=7), zorder=4)
            ax2.annotate("", xy=(nxt["sep"], nxt["pnmi"]), xytext=(pt["sep"], pt["pnmi"]), arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=1.7, shrinkA=6, shrinkB=7), zorder=4)

    ax1.axvspan(0, oracle_mlp + 5.0, ymin=0.68, ymax=1.0, color=IEEE_TINT, alpha=0.9, zorder=1)
    ax1.axvline(chance, color=GRAY_DARK, linestyle="--", linewidth=1.0, label=f"Uniform Chance ({chance:.2f}%)")
    ax1.axvline(oracle_mlp, color=CHARCOAL, linestyle=":", linewidth=1.2)
    ax1.set_xlim(-2, 105)
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel("Unseen-Speaker MLP Probe Accuracy (%)  [Lower = Better]")
    ax1.set_ylabel("Phone-Normalized Mutual Information (PNMI)  [Higher = Better]")
    ax1.set_title("A. Speaker Probe Erasure Trajectory")
    ax1.grid(True, linestyle=":", color=GRAY_GRID, alpha=0.55)

    ax2.axvspan(0.0, 0.15, ymin=0.68, ymax=1.0, color=IEEE_TINT, alpha=0.9, zorder=1)
    ax2.axvline(0.0, color=GRAY_DARK, linestyle="--", linewidth=1.0, label="Complete Erasure (EER = 50%)")
    ax2.set_xlim(-0.04, 1.05)
    ax2.set_xlabel("Verification Separability (1 - 2 × EER)  [0 = Random]")
    ax2.set_title("B. Verification Erasure Trajectory (EER → 48.19%)")
    ax2.grid(True, linestyle=":", color=GRAY_GRID, alpha=0.55)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    merged = {}
    for h, lb in list(zip(handles1, labels1)) + list(zip(handles2, labels2)):
        merged.setdefault(lb, h)
    fig.legend(merged.values(), merged.keys(), loc="lower center", ncol=4, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 0.015))

    fig.suptitle("Purity vs. Unseen-Speaker Leakage Progression: Frozen HuBERT-L9 → Phase 2A → Phase 2B", fontsize=12.0, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0.01, 0.13, 0.99, 0.94])
    out_path = IEEE_FIG_DIR / "fig_ieee_3_frontier_trajectory.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def plot_ieee_fig4_before_after_tsne() -> Path:
    """IEEE-harmonized 2x2 t-SNE scatter with restrained Blue/Gray palette & distinct marker shapes."""
    d = np.load(FIG9_SAMPLE_CACHE, allow_pickle=False)
    hub_s, p2b_s, y_ph, y_spk, top_phones = (
        d["hub_frames"], d["p2b_frames"], d["phones"], d["speakers"], d["top_phones"]
    )
    vocab = [str(x) for x in np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)["base_phone_vocab"].tolist()]
    top_spks = sorted(np.unique(y_spk).tolist())

    tsne_hub = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(
        PCA(n_components=50, random_state=42).fit_transform(hub_s)
    )
    tsne_p2b = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(
        PCA(n_components=50, random_state=42).fit_transform(p2b_s)
    )

    # Restrained print-safe navy/blue/slate/charcoal shades + distinct marker shapes
    ph_styles = [
        ("#002855", "o"), ("#00629B", "s"), ("#3B87B8", "^"), ("#7FAFD0", "D"),
        ("#1A1A1A", "v"), ("#4B5563", "P"), ("#6B7280", "X"), ("#9CA3AF", "*"),
    ]
    spk_styles = [
        ("#002855", "o"), ("#00629B", "s"), ("#4A89B8", "^"),
        ("#1A1A1A", "D"), ("#5B6770", "v"), ("#8C969E", "P"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2))
    for row_idx, (proj, lbl) in enumerate([
        (tsne_hub, "Frozen HuBERT-base L9\n(768-D → PCA-50 → t-SNE)"),
        (tsne_p2b, "Phase 2B Best K=200, Step 5,000\n(256-D → PCA-50 → t-SNE)"),
    ]):
        for p_i, p_id in enumerate(top_phones):
            m = y_ph == p_id
            col, mk = ph_styles[p_i % len(ph_styles)]
            axes[row_idx, 0].scatter(proj[m, 0], proj[m, 1], s=10, alpha=0.68, color=col, marker=mk, label=vocab[int(p_id)])
        axes[row_idx, 0].set_title(f"{lbl} — Base Phoneme", fontsize=10.2, pad=6)
        axes[row_idx, 0].grid(True, linestyle=":", color=GRAY_GRID, alpha=0.45)
        if row_idx == 0:
            axes[row_idx, 0].legend(loc="best", markerscale=1.8, fontsize=8.0, ncol=2)

        for s_i, s_id in enumerate(top_spks):
            m = y_spk == s_id
            col, mk = spk_styles[s_i % len(spk_styles)]
            axes[row_idx, 1].scatter(proj[m, 0], proj[m, 1], s=10, alpha=0.68, color=col, marker=mk, label=f"Speaker {s_id}")
        axes[row_idx, 1].set_title(f"{lbl} — Unseen Speaker ID", fontsize=10.2, pad=6)
        axes[row_idx, 1].grid(True, linestyle=":", color=GRAY_GRID, alpha=0.45)
        if row_idx == 0:
            axes[row_idx, 1].legend(loc="best", markerscale=1.8, fontsize=8.0, ncol=2)

    fig.suptitle(
        f"Before vs. After Phase 2B Adaptation ({len(y_ph)} Identical Unseen-Speaker Speech Frames)\n"
        "Qualitative 2D intuition; all metrics computed in full high-dimensional space",
        fontsize=12.0,
        fontweight="bold",
        color=CHARCOAL,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92], w_pad=2.8, h_pad=2.2)
    out_path = IEEE_FIG_DIR / "fig_ieee_4_before_after_tsne.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out_path


def main() -> None:
    IEEE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        plot_ieee_fig1_contingency_heatmaps,
        plot_ieee_fig2_training_health,
        plot_ieee_fig3_frontier_trajectory,
        plot_ieee_fig4_before_after_tsne,
    ):
        p = fn()
        print("GENERATED_IEEE_FIG:", p)


if __name__ == "__main__":
    main()
