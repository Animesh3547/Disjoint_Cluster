"""Phase 2B Final Pitch Diagnostics & Figures (fig7, fig8, fig9) without full re-inference."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from train_phase2b_cloud import SpinDCModel, _normalize_tensor_wav, load_lightweight_checkpoint, resolve_device

ROOT_DIR = Path(__file__).resolve().parents[1]
PHASE1_SB_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
PHASE2A_PATH = ROOT_DIR / "outputs" / "phase2" / "spin_pilot_k200_results.json"
GATE5_SB_PATH = ROOT_DIR / "outputs" / "phase2" / "gate5_full_scoreboard.json"
PHASE2B_BEST_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_ls100_best_5gate_results.json"
PHASE2B_2500_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_ls100_step2500_5gate_results.json"
HEALTH_JSON_PATH = ROOT_DIR / "outputs" / "phase2b" / "health_history.json"
TRAIN_LOG_PATH = ROOT_DIR / "outputs" / "phase2b" / "train_log.json"
PHASE2B_BEST_CKPT = ROOT_DIR / "outputs" / "phase2b" / "phase2b_best.pt"

HUBERT_CACHE = ROOT_DIR / "outputs" / "phase1" / "cache" / "hubert_l9"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"
METADATA_CSV_PATH = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_metadata.csv"

FIG_DIR = ROOT_DIR / "outputs" / "phase2b" / "figures"
CACHE_DIR = ROOT_DIR / "outputs" / "phase2b" / "cache"
PITCH_DIAG_PATH = ROOT_DIR / "outputs" / "phase2b" / "phase2b_pitch_diagnostics.json"

CHARCOAL = "#1F2937"
SLATE = "#4B5563"
BORDER = "#D1D5DB"
ACCENT_BLUE = "#1E40AF"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
GREEN = "#15803D"

plt.rcParams.update({
    "text.color": CHARCOAL,
    "axes.labelcolor": CHARCOAL,
    "axes.edgecolor": BORDER,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "font.size": 10,
})

ARTICULATORY_FAMILIES: dict[str, list[str]] = {
    "Stops": ["P", "B", "T", "D", "K", "G"],
    "Fricatives": ["F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"],
    "Affricates": ["CH", "JH"],
    "Nasals/Liquids": ["M", "N", "NG", "L", "R", "W", "Y"],
    "Vowels": ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"],
}


def _compute_flicker_row(name: str, k: int, dedup_bps: float) -> dict[str, Any]:
    bits_per_token = math.log2(k)
    tokens_per_sec = dedup_bps / bits_per_token
    ms_per_token = 1000.0 / tokens_per_sec
    return {
        "model": name,
        "k": int(k),
        "dedup_bitrate_bps": round(float(dedup_bps), 2),
        "dedup_tokens_per_sec": round(float(tokens_per_sec), 2),
        "mean_segment_duration_ms": round(float(ms_per_token), 2),
    }


def _compute_cached_hubert_family_collisions() -> dict[str, dict[str, Any]]:
    """Compute full 1,584-utterance intra-family collisions from cached HuBERT-L9 K=200 IDs."""
    meta = np.load(HUBERT_CACHE / "view_b_unseen_test_meta.npz", allow_pickle=False)
    c_ids = np.load(HUBERT_CACHE / "view_b_unseen_test_k200_ids.npy")
    p_ids = meta["phones_flat"]
    npz_align = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    vocab = [str(x) for x in npz_align["base_phone_vocab"].tolist()]
    vocab_idx = {p: i for i, p in enumerate(vocab)}

    def _overlap(pa: str, pb: str) -> float:
        ha = np.bincount(c_ids[p_ids == vocab_idx[pa]], minlength=200).astype(np.float64)
        hb = np.bincount(c_ids[p_ids == vocab_idx[pb]], minlength=200).astype(np.float64)
        ha /= max(1.0, ha.sum())
        hb /= max(1.0, hb.sum())
        return float(np.minimum(ha, hb).sum())

    out: dict[str, dict[str, Any]] = {}
    for fam, phones in ARTICULATORY_FAMILIES.items():
        valid = [p for p in phones if p in vocab_idx]
        pair_scores: list[tuple[float, str, str]] = []
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                pair_scores.append((_overlap(valid[i], valid[j]), valid[i], valid[j]))
        pair_scores.sort(key=lambda x: -x[0])
        worst = pair_scores[0]
        out[fam] = {
            "mean_intra_family_collision": round(float(np.mean([x[0] for x in pair_scores])), 4),
            "max_intra_family_collision": round(float(worst[0]), 4),
            "worst_pair": f"{worst[1]}-{worst[2]}",
        }
    return out


def build_pitch_diagnostics() -> dict[str, Any]:
    """Build phase2b_pitch_diagnostics.json from saved JSONs and directory audit."""
    p1_sb = json.loads(PHASE1_SB_PATH.read_text(encoding="utf-8"))
    p1_by_name = {r["model"]: r for r in p1_sb["models"]}
    p2a = json.loads(PHASE2A_PATH.read_text(encoding="utf-8"))
    p2b_2500 = json.loads(PHASE2B_2500_PATH.read_text(encoding="utf-8"))
    p2b_best = json.loads(PHASE2B_BEST_PATH.read_text(encoding="utf-8"))

    flicker_rows = [
        _compute_flicker_row("Oracle Phoneme Floor", 41, p1_by_name["Oracle Phoneme Floor"]["dedup_bitrate_bps"]),
        _compute_flicker_row("Frozen HuBERT-L9 (K=200)", 200, p1_by_name["HuBERT-base L9 k-means (K=200)"]["dedup_bitrate_bps"]),
        _compute_flicker_row("Phase 2A Pilot (352 steps)", 200, p2a["stage1_metrics"]["gate4_codebook_health"]["deduplicated_bitrate_bps"]),
        _compute_flicker_row("Phase 2B (step 2500)", 200, p2b_2500["stage1_metrics"]["gate4_codebook_health"]["deduplicated_bitrate_bps"]),
        _compute_flicker_row("Phase 2B Best (step 5000)", 200, p2b_best["stage1_metrics"]["gate4_codebook_health"]["deduplicated_bitrate_bps"]),
    ]

    best_g5 = p2b_best["stage1_metrics"]["gate5_phonetic_disjointness_and_stability"]
    best_targeted = p2b_best["targeted_voicing_pair_collisions"]
    hub_fam = _compute_cached_hubert_family_collisions()

    # Exact persisted pairs from phase2b_ls100_best_5gate_results.json (zero fabrication)
    best_family_breakdown = {
        "Stops": {
            "observed_pairs_in_json": [{"pair": "G-K", "overlap": best_targeted["G-K"]}],
            "note": "No Stop pair appeared in top-3 worst collisions (all other Stop pairs <= 0.7131).",
            "hubert_l9_k200_reference": hub_fam["Stops"],
        },
        "Fricatives": {
            "observed_pairs_in_json": [
                {"pair": "F-TH", "overlap": 0.7672},
                {"pair": "SH-ZH", "overlap": best_targeted["SH-ZH"]},
            ],
            "note": "Primary residual bottleneck (voicing & place confusion in fricatives).",
            "hubert_l9_k200_reference": hub_fam["Fricatives"],
        },
        "Affricates": {
            "observed_pairs_in_json": [{"pair": "CH-JH", "overlap": best_targeted["CH-JH"]}],
            "note": "Voiced/unvoiced affricate pair remains elevated.",
            "hubert_l9_k200_reference": hub_fam["Affricates"],
        },
        "Nasals/Liquids": {
            "observed_pairs_in_json": [],
            "note": "Not persisted in phase2b_ls100_best_5gate_results.json (only top-3 + G-K/CH-JH/SH-ZH saved; all pairs <= 0.7131).",
            "hubert_l9_k200_reference": hub_fam["Nasals/Liquids"],
        },
        "Vowels": {
            "observed_pairs_in_json": [{"pair": "AA-AO", "overlap": 0.7131}],
            "note": "AA-AO low-back vowel merger ranks #3 overall.",
            "hubert_l9_k200_reference": hub_fam["Vowels"],
        },
    }

    mrt_dir = ROOT_DIR / "data" / "raw" / "mrt"
    vctk_dir = ROOT_DIR / "data" / "raw" / "vctk"
    mrt_files = [p for p in mrt_dir.rglob("*") if p.is_file()] if mrt_dir.exists() else []
    vctk_files = [p for p in vctk_dir.rglob("*") if p.is_file()] if vctk_dir.exists() else []

    diag = {
        "token_flicker_and_duration": flicker_rows,
        "phase2b_best_overall_collision_stats": {
            "mean_inter_phoneme_collision": round(best_g5["mean_inter_phoneme_collision"], 4),
            "max_inter_phoneme_collision": round(best_g5["max_inter_phoneme_collision"], 4),
            "persisted_top3_worst_pairs": best_g5["worst_colliding_phone_pairs"],
            "targeted_voicing_pairs": best_targeted,
            "note_top5_pairs": (
                "phase2b_ls100_best_5gate_results.json persists top-3 worst pairs (F-TH=0.7672, "
                "SH-ZH=0.7556, AA-AO=0.7131) plus targeted pairs (CH-JH=0.6672, G-K=0.3328); "
                "all 5 distinct persisted pairs are reported explicitly without re-running 1,584-utt inference."
            ),
        },
        "articulatory_family_collisions": best_family_breakdown,
        "phase3a_data_readiness": {
            "mrt_raw_dir": "data/raw/mrt/",
            "mrt_file_count": len(mrt_files),
            "mrt_status": "awaiting_raw_files" if len(mrt_files) == 0 else "staged",
            "vctk_raw_dir": "data/raw/vctk/",
            "vctk_file_count": len(vctk_files),
            "vctk_status": "awaiting_raw_files" if len(vctk_files) == 0 else "staged",
        },
    }

    PITCH_DIAG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PITCH_DIAG_PATH.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


def plot_fig7_training_curves() -> Path:
    """3-panel training health plot from outputs/phase2b/health_history.json."""
    hist = json.loads(HEALTH_JSON_PATH.read_text(encoding="utf-8"))
    steps = [r["step"] for r in hist]
    train_loss = [r["train_loss"] for r in hist]
    val_loss = [r["val_loss"] for r in hist]
    util_pct = [r["val_active_util"] * 100.0 for r in hist]
    norm_ppl = [r["val_norm_perplexity"] for r in hist]
    grad_norm = [r["grad_norm"] for r in hist]
    skips = [r["scaler_skips"] for r in hist]

    best_row = min(hist, key=lambda r: r["val_loss"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ax1.plot(steps, train_loss, label="Train Loss", color=ACCENT_BLUE, linewidth=2.0)
    ax1.plot(steps, val_loss, label="Val Loss (15 Held-Out Spks)", color=CRIMSON, linewidth=2.0, linestyle="--")
    ax1.scatter([best_row["step"]], [best_row["val_loss"]], color=GREEN, s=80, zorder=5, label=f"Best@{best_row['step']} ({best_row['val_loss']:.3f})")
    ax1.annotate(
        f"gap = {best_row['overfit_gap']:+.4f}",
        xy=(best_row["step"], best_row["val_loss"]),
        xytext=(3100, 5.2),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2),
        fontsize=8.5,
        color=GREEN,
        fontweight="bold",
    )
    ax1.set_title("A. Train vs. Validation Loss")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("DC-Spin + Temporal Loss")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.2)

    ax2.plot(steps, util_pct, label="Val Active Util (%)", color=TEAL, linewidth=2.0)
    ax2_r = ax2.twinx()
    ax2_r.plot(steps, norm_ppl, label="Val Norm Perplexity", color=PURPLE, linewidth=2.0, linestyle="-.")
    ax2.set_title("B. Codebook Utilization & Perplexity")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Active Utilization (%)", color=TEAL)
    ax2_r.set_ylabel("Normalized Perplexity", color=PURPLE)
    ax2.set_ylim(85, 102)
    ax2_r.set_ylim(0.70, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.5)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8.2)

    ax3.plot(steps, grad_norm, label="Grad Norm (clipped ≤ 1.0)", color=AMBER, linewidth=1.8)
    ax3.plot(steps, skips, label=f"FP16 Scaler Skips (total={skips[-1]})", color=GREEN, linewidth=1.8, linestyle="--")
    ax3.set_title("C. Gradient Norm & FP16 Stability")
    ax3.set_xlabel("Optimizer Step")
    ax3.set_ylabel("L2 Grad Norm / Skip Count")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Phase 2B (LibriSpeech train-clean-100, 1x T4 fp16) — 5,000-Step Training Health", fontsize=12.5, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = FIG_DIR / "fig7_phase2b_training_curves.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig8_frontier_progression() -> Path:
    """Purity-vs-Leakage Frontier showing HuBERT-L9 -> Phase 2A -> Phase 2B (2500 -> 5000)."""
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

    prog = [
        {"label": "Frozen HuBERT-L9 (K=200)", "mlp": hub200["mlp_probe_pct"], "sep": max(0.0, 1.0 - 2.0 * (hub200["verification_eer_pct"] / 100.0)), "pnmi": hub200["pnmi"], "color": ACCENT_BLUE, "marker": "o", "size": 110},
        _pt("Phase 2A Pilot (352 steps)", p2a, AMBER, "D", 110),
        _pt("Phase 2B (step 2500)", p2b_2500, PURPLE, "^", 120),
        _pt("Phase 2B Best (step 5000)", p2b_best, CRIMSON, "*", 240),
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
        "Phase 2B (step 2500)": (-120, -48),
        "Phase 2B Best (step 5000)": (-128, -22),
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
        "Phase 2B (step 2500)": (6, -62),
        "Phase 2B Best (step 5000)": (22, -32),
    }
    leader = dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=0, shrinkB=4)

    for bg in bg_points:
        ax1.scatter(bg["mlp"], bg["pnmi"], c=BORDER, s=55, zorder=2, edgecolors="#64748B", linewidths=0.5)
        ax1.annotate(
            bg["label"],
            (bg["mlp"], bg["pnmi"]),
            xytext=panel_a_offsets.get(bg["label"], (6, 4)),
            textcoords="offset points",
            fontsize=7.6,
            color=SLATE,
            arrowprops=leader,
        )
        ax2.scatter(bg["sep"], bg["pnmi"], c=BORDER, s=55, zorder=2, edgecolors="#64748B", linewidths=0.5)
        ax2.annotate(
            bg["label"],
            (bg["sep"], bg["pnmi"]),
            xytext=panel_b_offsets.get(bg["label"], (6, 4)),
            textcoords="offset points",
            fontsize=7.6,
            color=SLATE,
            arrowprops=leader,
        )

    ax1.scatter(oracle_mlp, oracle["pnmi"], c=GREEN, marker="*", s=250, zorder=5, label="Oracle Phoneme Floor")
    ax1.annotate("Oracle Phoneme Floor", (oracle_mlp, oracle["pnmi"]), xytext=(10, -3), textcoords="offset points", fontsize=8.3, fontweight="bold", color=GREEN)
    oracle_sep = max(0.0, 1.0 - 2.0 * (oracle["verification_eer_pct"] / 100.0))
    ax2.scatter(oracle_sep, oracle["pnmi"], c=GREEN, marker="*", s=250, zorder=5, label="Oracle Phoneme Floor")
    ax2.annotate("Oracle Phoneme Floor", (oracle_sep, oracle["pnmi"]), xytext=(10, -3), textcoords="offset points", fontsize=8.3, fontweight="bold", color=GREEN)

    for i, pt in enumerate(prog):
        ax1.scatter(pt["mlp"], pt["pnmi"], c=pt["color"], marker=pt["marker"], s=pt["size"], zorder=5, edgecolors="white", linewidths=0.8, label=pt["label"])
        ax2.scatter(pt["sep"], pt["pnmi"], c=pt["color"], marker=pt["marker"], s=pt["size"], zorder=5, edgecolors="white", linewidths=0.8, label=pt["label"])
        ax1.annotate(
            pt["label"],
            (pt["mlp"], pt["pnmi"]),
            xytext=panel_a_offsets[pt["label"]],
            textcoords="offset points",
            fontsize=8.1,
            fontweight="bold" if i == 3 else "normal",
            color=CHARCOAL,
            arrowprops=dict(arrowstyle="-", color=pt["color"], lw=0.85, shrinkA=0, shrinkB=5),
        )
        ax2.annotate(
            pt["label"],
            (pt["sep"], pt["pnmi"]),
            xytext=panel_b_offsets[pt["label"]],
            textcoords="offset points",
            fontsize=8.1,
            fontweight="bold" if i == 3 else "normal",
            color=CHARCOAL,
            arrowprops=dict(arrowstyle="-", color=pt["color"], lw=0.85, shrinkA=0, shrinkB=5),
        )
        if i + 1 < len(prog):
            nxt = prog[i + 1]
            ax1.annotate("", xy=(nxt["mlp"], nxt["pnmi"]), xytext=(pt["mlp"], pt["pnmi"]), arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=1.7, shrinkA=6, shrinkB=7), zorder=4)
            ax2.annotate("", xy=(nxt["sep"], nxt["pnmi"]), xytext=(pt["sep"], pt["pnmi"]), arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=1.7, shrinkA=6, shrinkB=7), zorder=4)

    ax1.axvspan(0, oracle_mlp + 5.0, ymin=0.68, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax1.axvline(chance, color=SLATE, linestyle="--", linewidth=1.0, label=f"Uniform Chance ({chance:.2f}%)")
    ax1.axvline(oracle_mlp, color=GREEN, linestyle=":", linewidth=1.2)
    ax1.set_xlim(-2, 105)
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel("Unseen-Speaker MLP Probe Accuracy (%)  [Lower = Better]")
    ax1.set_ylabel("Phone-Normalized Mutual Information (PNMI)  [Higher = Better]")
    ax1.set_title("A. Speaker Probe Erasure Trajectory")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.axvspan(0.0, 0.15, ymin=0.68, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax2.axvline(0.0, color=SLATE, linestyle="--", linewidth=1.0, label="Complete Erasure (EER = 50%)")
    ax2.set_xlim(-0.04, 1.05)
    ax2.set_xlabel("Verification Separability (1 - 2 × EER)  [0 = Random]")
    ax2.set_title("B. Verification Erasure Trajectory (EER -> 48.19%)")
    ax2.grid(True, linestyle=":", alpha=0.5)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    merged = {}
    for h, lb in list(zip(handles1, labels1)) + list(zip(handles2, labels2)):
        merged.setdefault(lb, h)
    fig.legend(merged.values(), merged.keys(), loc="lower center", ncol=4, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 0.015))

    fig.suptitle("Purity vs. Unseen-Speaker Leakage Progression: Frozen HuBERT-L9 -> Phase 2A -> Phase 2B", fontsize=12.5, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0.01, 0.13, 0.99, 0.94])
    out_path = FIG_DIR / "fig8_phase2b_frontier_progression.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def _extract_small_sample_for_fig9() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Run phase2b_best.pt on just 60 utterances (10 per top-6 speaker) and cache for fig9."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "fig9_60utt_sample.npz"

    npz_align = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    vocab = [str(x) for x in npz_align["base_phone_vocab"].tolist()]

    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=False)
        return d["hub_frames"], d["p2b_frames"], d["phones"], d["speakers"], d["top_phones"], vocab

    hub_frames_all = np.load(HUBERT_CACHE / "view_b_unseen_test_frames_l9.npy", mmap_mode="r")
    hub_meta = np.load(HUBERT_CACHE / "view_b_unseen_test_meta.npz", allow_pickle=False)
    offsets = hub_meta["offsets"]
    utt_ids = hub_meta["utterance_ids"]
    spk_per_utt = hub_meta["speaker_ids"]
    phones_all = hub_meta["phones_flat"]

    # Pick top 6 unseen speakers by frame count, and 10 utterances each (= 60 utts total)
    non_sil = phones_all != 0
    spks_flat = np.concatenate([np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i])) for i in range(len(spk_per_utt))])
    spk_vals, spk_counts = np.unique(spks_flat[non_sil], return_counts=True)
    top_spks = [str(s) for s in spk_vals[np.argsort(-spk_counts)[:6]]]

    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    wav_by_utt = dict(zip(df["utterance_id"], df["wav_path"]))

    selected_utt_indices: list[int] = []
    for spk in top_spks:
        matches = [i for i, s in enumerate(spk_per_utt) if str(s) == spk][:10]
        selected_utt_indices.extend(matches)

    device, _ = resolve_device()
    ckpt_meta = torch.load(PHASE2B_BEST_CKPT, map_location="cpu", weights_only=True)
    cfg = ckpt_meta["config"]
    model = SpinDCModel(num_clusters=int(cfg["k"]), aux_clusters=0, proj_dim=int(cfg["proj_dim"]), temperature=float(cfg["temperature"]))
    load_lightweight_checkpoint(model, PHASE2B_BEST_CKPT, map_location="cpu")
    model.to(device).eval()

    hub_list, p2b_list, ph_list, spk_list = [], [], [], []
    with torch.no_grad():
        for u_idx in selected_utt_indices:
            uid = str(utt_ids[u_idx])
            spk = str(spk_per_utt[u_idx])
            s0, s1 = int(offsets[u_idx]), int(offsets[u_idx + 1])
            h_seg = np.asarray(hub_frames_all[s0:s1], dtype=np.float32)
            p_seg = np.asarray(phones_all[s0:s1], dtype=np.int32)

            wav, _ = sf.read(ROOT_DIR / wav_by_utt[uid], dtype="float32", always_2d=False)
            inp = torch.from_numpy(_normalize_tensor_wav(wav)).unsqueeze(0).to(device)
            z_seg = model(inp)["z"].squeeze(0).cpu().numpy().astype(np.float32)

            mlen = min(len(h_seg), len(z_seg), len(p_seg))
            hub_list.append(h_seg[:mlen])
            p2b_list.append(z_seg[:mlen])
            ph_list.append(p_seg[:mlen])
            spk_list.extend([spk] * mlen)

    del model
    if device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()

    hub_cat = np.concatenate(hub_list, axis=0)
    p2b_cat = np.concatenate(p2b_list, axis=0)
    ph_cat = np.concatenate(ph_list, axis=0)
    spk_arr = np.asarray(spk_list, dtype=str)

    # Filter to top 8 non-SIL base phonemes and sample 3,600 frames deterministically
    ph_vals, ph_counts = np.unique(ph_cat[ph_cat != 0], return_counts=True)
    top_phones = ph_vals[np.argsort(-ph_counts)[:8]]
    cand = np.where(np.isin(ph_cat, top_phones))[0]
    rng = np.random.default_rng(42)
    chosen = np.sort(rng.choice(cand, size=min(3600, len(cand)), replace=False))

    hub_s = hub_cat[chosen]
    p2b_s = p2b_cat[chosen]
    ph_s = ph_cat[chosen]
    spk_s = spk_arr[chosen]

    np.savez(cache_path, hub_frames=hub_s, p2b_frames=p2b_s, phones=ph_s, speakers=spk_s, top_phones=top_phones)
    return hub_s, p2b_s, ph_s, spk_s, top_phones, vocab


def plot_fig9_before_vs_after_pca_tsne() -> Path:
    """2x2 t-SNE comparing Frozen HuBERT-L9 vs Phase 2B Best (step 5000) on identical frames."""
    hub_s, p2b_s, y_ph, y_spk, top_phones, vocab = _extract_small_sample_for_fig9()
    top_spks = sorted(np.unique(y_spk).tolist())

    tsne_hub = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(
        PCA(n_components=50, random_state=42).fit_transform(hub_s)
    )
    tsne_p2b = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(
        PCA(n_components=50, random_state=42).fit_transform(p2b_s)
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.4))
    ph_cmap = plt.get_cmap("tab10")
    spk_cmap = plt.get_cmap("Dark2")

    for row_idx, (proj, lbl) in enumerate([
        (tsne_hub, "Frozen HuBERT-base L9\n(768-D -> PCA-50 -> t-SNE)"),
        (tsne_p2b, "Phase 2B Best K=200, Step 5000\n(256-D -> PCA-50 -> t-SNE)"),
    ]):
        for p_i, p_id in enumerate(top_phones):
            m = y_ph == p_id
            axes[row_idx, 0].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.65, color=ph_cmap(p_i), label=vocab[int(p_id)])
        axes[row_idx, 0].set_title(f"{lbl} — Base Phoneme", fontsize=10.5, pad=6)
        axes[row_idx, 0].grid(True, linestyle=":", alpha=0.4)
        if row_idx == 0:
            axes[row_idx, 0].legend(loc="best", markerscale=2.2, fontsize=8, ncol=2)

        for s_i, s_id in enumerate(top_spks):
            m = y_spk == s_id
            axes[row_idx, 1].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.65, color=spk_cmap(s_i), label=f"Spk {s_id}")
        axes[row_idx, 1].set_title(f"{lbl} — Unseen Speaker ID", fontsize=10.5, pad=6)
        axes[row_idx, 1].grid(True, linestyle=":", alpha=0.4)
        if row_idx == 0:
            axes[row_idx, 1].legend(loc="best", markerscale=2.2, fontsize=8, ncol=2)

    fig.suptitle(
        f"Before vs. After Phase 2B Adaptation ({len(y_ph)} Identical Unseen-Speaker Speech Frames)\n"
        "Qualitative 2D intuition; all metrics computed in full high-dimensional space",
        fontsize=12.5,
        fontweight="bold",
        color=CHARCOAL,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92], w_pad=2.8, h_pad=2.2)
    out_path = FIG_DIR / "fig9_phase2b_before_vs_after_pca_tsne.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    diag = build_pitch_diagnostics()
    f7 = plot_fig7_training_curves()
    f8 = plot_fig8_frontier_progression()
    f9 = plot_fig9_before_vs_after_pca_tsne()
    print("DIAG_SAVED:", PITCH_DIAG_PATH)
    for p in (f7, f8, f9):
        print("GENERATED_FIG:", p)


if __name__ == "__main__":
    main()
