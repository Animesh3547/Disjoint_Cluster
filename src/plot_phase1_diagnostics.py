"""Phase 1C: Generate 4 publication-grade 300 DPI diagnostic figures from cached Phase 1 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT_DIR = Path(__file__).resolve().parents[1]
SCOREBOARD_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
PHASE0_AUDIT_PATH = ROOT_DIR / "outputs" / "phase0" / "phase0_audit.json"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"
MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
FIG_DIR = ROOT_DIR / "outputs" / "phase1" / "figures"

# Palette aligned with user.md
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
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


def plot_fig1_frontier(sb: dict[str, Any]) -> Path:
    """Plot Purity (PNMI) vs. Unseen-Speaker Leakage frontier across all Phase 1 models."""
    models = sb["models"]
    chance = sb["delta_summary"]["uniform_chance_floor_pct"]
    oracle_mlp = sb["delta_summary"]["oracle_mlp_probe_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True)

    style_map = {
        "Oracle": (GREEN, "*", 220),
        "EnCodec": (CRIMSON, "s", 90),
        "Mimi": (PURPLE, "D", 90),
        "HuBERT": (ACCENT_BLUE, "o", 90),
        "WavLM": (TEAL, "^", 95),
    }

    for row in models:
        name = row["model"]
        color, marker, size = SLATE, "o", 80
        for key, st in style_map.items():
            if key in name:
                color, marker, size = st
                break
        pnmi = row["pnmi"]
        mlp_pct = row["mlp_probe_pct"]
        sep = max(0.0, 1.0 - 2.0 * (row["verification_eer_pct"] / 100.0))

        short_lbl = (
            name.replace("HuBERT-base L9 k-means ", "HuBERT ")
            .replace("WavLM-base+ L11 k-means ", "WavLM ")
            .replace("EnCodec 24 kHz RVQ-1", "EnCodec RVQ-1")
            .replace("Kyutai Mimi L1", "Mimi L1")
            .replace("Oracle Phoneme Floor", "Oracle (K=41)")
        )

        ax1.scatter(mlp_pct, pnmi, c=color, marker=marker, s=size, zorder=4, edgecolors="white", linewidths=0.8)
        ax1.annotate(short_lbl, (mlp_pct, pnmi), xytext=(6, 4), textcoords="offset points", fontsize=8.2, color=CHARCOAL)

        ax2.scatter(sep, pnmi, c=color, marker=marker, s=size, zorder=4, edgecolors="white", linewidths=0.8)
        ax2.annotate(short_lbl, (sep, pnmi), xytext=(6, 4), textcoords="offset points", fontsize=8.2, color=CHARCOAL)

    # Target zone shading (high PNMI, low speaker leakage)
    ax1.axvspan(0, oracle_mlp + 5.0, ymin=0.68, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax1.text(chance + 1.0, 0.90, "Stage 1 Target Zone\n(High PNMI, Low Leakage)", fontsize=8.5, color=GREEN, fontweight="bold")
    ax1.axvline(chance, color=SLATE, linestyle="--", linewidth=1.1, label=f"Uniform Chance ({chance:.2f}%)")
    ax1.axvline(oracle_mlp, color=GREEN, linestyle=":", linewidth=1.3, label=f"Oracle Text Floor ({oracle_mlp:.2f}%)")

    ax2.axvspan(0.0, 0.15, ymin=0.68, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax2.text(0.02, 0.90, "Stage 1 Target Zone\n(EER ≈ 50%)", fontsize=8.5, color=GREEN, fontweight="bold")
    ax2.axvline(0.0, color=SLATE, linestyle="--", linewidth=1.1, label="Perfect Erasure (EER=50%)")

    ax1.set_xlabel("Unseen-Speaker MLP Probe Accuracy (%)  [Lower = Better Erasure]")
    ax1.set_ylabel("Phone-Normalized Mutual Information (PNMI)  [Higher = Better]")
    ax1.set_title("A. Speaker Probe Leakage vs. Phonetic Purity")
    ax1.set_xlim(0, 105)
    ax1.set_ylim(0, 1.07)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8)

    ax2.set_xlabel("Speaker Verification Separability (1 - 2 × EER)  [0 = Random]")
    ax2.set_title("B. Verification Separability vs. Phonetic Purity")
    ax2.set_xlim(-0.04, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8)

    fig.suptitle("Phase 1 Frozen Baselines: Phonetic Purity vs. Unseen-Speaker Leakage Frontier (24 Unseen Speakers)", fontsize=12.5, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "fig1_purity_vs_leakage_frontier.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _load_hubert_or_wavlm_cluster_ids(subdir: str, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache = ROOT_DIR / "outputs" / "phase1" / "cache" / subdir
    meta = np.load(cache / "view_b_unseen_test_meta.npz", allow_pickle=False)
    ids = np.load(cache / f"view_b_unseen_test_k{k}_ids.npy")
    offsets = meta["offsets"]
    spk_per_utt = meta["speaker_ids"]
    spks_flat = np.concatenate([
        np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i]))
        for i in range(len(spk_per_utt))
    ])
    return ids, meta["phones_flat"], spks_flat


def _load_codec_cluster_ids(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz = np.load(npz_path, allow_pickle=False)
    offsets = npz["offsets"]
    spk_per_utt = npz["speaker_ids"]
    spks_flat = np.concatenate([
        np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i]))
        for i in range(len(spk_per_utt))
    ])
    return npz["codes_flat"], npz["phones_flat"], spks_flat


def _build_sorted_contingencies(
    c_ids: np.ndarray,
    p_ids: np.ndarray,
    s_strs: np.ndarray,
    top_n_clusters: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Build P(phone|cluster) and P(speaker|cluster) matrices for top active clusters."""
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

    # Sort clusters by peak phone index for diagonal clarity
    peak_p = np.argmax(cp_norm, axis=1)
    sort_idx = np.argsort(peak_p)
    return cp_norm[sort_idx], cs_norm[sort_idx]


def plot_fig2_dual_contingency_heatmaps() -> Path:
    """Plot P(phone | cluster) vs P(speaker | cluster) for EnCodec, HuBERT K=200, and Mimi."""
    sources: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    enc_npz = ROOT_DIR / "outputs" / "phase1" / "cache" / "encodec_rvq1" / "view_b_unseen_test_rvq1.npz"
    if enc_npz.exists():
        sources.append(("EnCodec 24 kHz RVQ-1 (Top 40 Clusters)", _load_codec_cluster_ids(enc_npz)))
    hub_cache = ROOT_DIR / "outputs" / "phase1" / "cache" / "hubert_l9" / "view_b_unseen_test_k200_ids.npy"
    if hub_cache.exists():
        sources.append(("HuBERT-base L9 K=200 (Top 40 Clusters)", _load_hubert_or_wavlm_cluster_ids("hubert_l9", 200)))
    mimi_npz = ROOT_DIR / "outputs" / "phase1" / "cache" / "mimi_l1" / "view_b_unseen_test_mimi_l1.npz"
    if mimi_npz.exists():
        sources.append(("Kyutai Mimi L1 (Top 40 Clusters)", _load_codec_cluster_ids(mimi_npz)))

    n_rows = len(sources)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.0, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (title, (c_ids, p_ids, s_strs)) in enumerate(sources):
        cp_norm, cs_norm = _build_sorted_contingencies(c_ids, p_ids, s_strs, top_n_clusters=40)
        im0 = axes[r_idx, 0].imshow(cp_norm, aspect="auto", cmap="Blues", vmin=0.0, vmax=0.6)
        axes[r_idx, 0].set_title(f"{title} — P(Phone | Cluster)")
        axes[r_idx, 0].set_xlabel("Base Phoneme Index (41 classes)")
        axes[r_idx, 0].set_ylabel("Sorted Clusters")
        fig.colorbar(im0, ax=axes[r_idx, 0], fraction=0.035, pad=0.02)

        im1 = axes[r_idx, 1].imshow(cs_norm, aspect="auto", cmap="Reds", vmin=0.0, vmax=0.25)
        axes[r_idx, 1].set_title(f"{title} — P(Unseen Speaker | Cluster)")
        axes[r_idx, 1].set_xlabel("Unseen Speaker Index (24 speakers; uniform = 0.042)")
        axes[r_idx, 1].set_ylabel("Sorted Clusters")
        fig.colorbar(im1, ax=axes[r_idx, 1], fraction=0.035, pad=0.02)

    fig.suptitle("Dual Contingency Diagnostics: Phonetic Specialization vs. Speaker Leakage", fontsize=12.5, fontweight="bold", color=CHARCOAL)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = FIG_DIR / "fig2_dual_contingency_heatmaps.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig3_codebook_health(sb: dict[str, Any]) -> Path:
    """Plot rank-ordered cluster usage p(c_k)*K vs uniform ideal 1.0 annotated with health metrics."""
    curves: list[tuple[str, np.ndarray, str, dict[str, Any]]] = []
    row_by_name = {r["model"]: r for r in sb["models"]}

    specs = [
        ("EnCodec 24 kHz RVQ-1", _load_codec_cluster_ids(ROOT_DIR / "outputs/phase1/cache/encodec_rvq1/view_b_unseen_test_rvq1.npz")[0], 1024, CRIMSON),
        ("HuBERT-base L9 k-means (K=200)", _load_hubert_or_wavlm_cluster_ids("hubert_l9", 200)[0], 200, ACCENT_BLUE),
        ("WavLM-base+ L11 k-means (K=200)", _load_hubert_or_wavlm_cluster_ids("wavlm_l11", 200)[0], 200, TEAL),
    ]
    mimi_path = ROOT_DIR / "outputs/phase1/cache/mimi_l1/view_b_unseen_test_mimi_l1.npz"
    if mimi_path.exists() and "Kyutai Mimi L1" in row_by_name:
        specs.append(("Kyutai Mimi L1", _load_codec_cluster_ids(mimi_path)[0], 2048, PURPLE))

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for name, c_ids, k, color in specs:
        if name not in row_by_name:
            continue
        r = row_by_name[name]
        counts = np.bincount(c_ids, minlength=k).astype(np.float64)
        probs = np.sort(counts / counts.sum())[::-1]
        x = np.linspace(0.0, 100.0, k)
        y = probs * k  # normalized by uniform 1/K
        erank_str = f"{r['effective_rank']:.1f}" if r["effective_rank"] is not None else "N/A"
        lbl = f"{name} | Util={r['active_utilization_pct']:.1f}%, PPL/K={r['normalized_perplexity']:.2f}, eRank={erank_str}"
        ax.plot(x, y + 1e-4, label=lbl, color=color, linewidth=1.8)

    ax.axhline(1.0, color=CHARCOAL, linestyle="--", linewidth=1.2, label="Uniform Ideal (p(c) = 1/K)")
    ax.set_yscale("log")
    ax.set_xlabel("Cluster Rank Percentile (% of K)")
    ax.set_ylabel("Relative Usage Frequency  [p(c_k) × K, log scale]")
    ax.set_title("Codebook Health Curves on 24 Unseen Test Speakers")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    out_path = FIG_DIR / "fig3_codebook_health_curves.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig4_embeddings_pca_tsne() -> Path:
    """2x2 PCA + t-SNE visualization of cached HuBERT-L9 unseen-speaker speech frames."""
    cache = ROOT_DIR / "outputs" / "phase1" / "cache" / "hubert_l9"
    frames = np.load(cache / "view_b_unseen_test_frames_l9.npy", mmap_mode="r")
    meta = np.load(cache / "view_b_unseen_test_meta.npz", allow_pickle=False)
    offsets = meta["offsets"]
    spk_per_utt = meta["speaker_ids"]
    phones_flat = meta["phones_flat"]

    npz_align = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    vocab = [str(x) for x in npz_align["base_phone_vocab"].tolist()]

    spks_flat = np.concatenate([
        np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i]))
        for i in range(len(spk_per_utt))
    ])

    # Top 8 frequent non-SIL phonemes and top 6 unseen speakers
    non_sil_mask = phones_flat != 0
    ph_vals, ph_counts = np.unique(phones_flat[non_sil_mask], return_counts=True)
    top_phones = ph_vals[np.argsort(-ph_counts)[:8]]
    spk_vals, spk_counts = np.unique(spks_flat[non_sil_mask], return_counts=True)
    top_spks = spk_vals[np.argsort(-spk_counts)[:6]]

    cand_mask = np.isin(phones_flat, top_phones) & np.isin(spks_flat, top_spks)
    cand_idx = np.where(cand_mask)[0]

    rng = np.random.default_rng(42)
    sample_size = min(3600, len(cand_idx))
    chosen = np.sort(rng.choice(cand_idx, size=sample_size, replace=False))

    X = np.asarray(frames[chosen], dtype=np.float32)
    y_ph = phones_flat[chosen]
    y_spk = spks_flat[chosen]

    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X)
    X_pca50 = PCA(n_components=50, random_state=42).fit_transform(X)
    tsne_2d = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(X_pca50)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.5))
    ph_cmap = plt.get_cmap("tab10")
    spk_cmap = plt.get_cmap("Dark2")

    for row_idx, (proj, method_name) in enumerate([(pca_2d, "PCA"), (tsne_2d, "t-SNE")]):
        for p_i, p_id in enumerate(top_phones):
            m = y_ph == p_id
            axes[row_idx, 0].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.65, color=ph_cmap(p_i), label=vocab[int(p_id)])
        axes[row_idx, 0].set_title(f"{method_name} — Colored by Base Phoneme (Top 8)")
        axes[row_idx, 0].grid(True, linestyle=":", alpha=0.4)
        if row_idx == 0:
            axes[row_idx, 0].legend(loc="best", markerscale=2.2, fontsize=8, ncol=2)

        for s_i, s_id in enumerate(top_spks):
            m = y_spk == s_id
            axes[row_idx, 1].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.65, color=spk_cmap(s_i), label=f"Spk {s_id}")
        axes[row_idx, 1].set_title(f"{method_name} — Colored by Unseen Speaker ID (6 Speakers)")
        axes[row_idx, 1].grid(True, linestyle=":", alpha=0.4)
        if row_idx == 0:
            axes[row_idx, 1].legend(loc="best", markerscale=2.2, fontsize=8, ncol=2)

    fig.suptitle(
        f"Frozen HuBERT-base Layer 9 Embeddings ({sample_size} Unseen-Speaker Speech Frames)\n"
        "Qualitative 2D intuition; all metrics computed in 768-D high-dimensional space",
        fontsize=12.5,
        fontweight="bold",
        color=CHARCOAL,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = FIG_DIR / "fig4_frozen_embeddings_pca_tsne.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sb = json.loads(SCOREBOARD_PATH.read_text(encoding="utf-8"))
    f1 = plot_fig1_frontier(sb)
    f2 = plot_fig2_dual_contingency_heatmaps()
    f3 = plot_fig3_codebook_health(sb)
    f4 = plot_fig4_embeddings_pca_tsne()
    for p in (f1, f2, f3, f4):
        print("GENERATED_FIG:", p)


if __name__ == "__main__":
    main()
