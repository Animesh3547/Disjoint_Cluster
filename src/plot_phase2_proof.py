"""Phase 2A: Generate before-vs-after proof figures and Docs/WORKSTATION_PROOF_PACKET.md."""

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
PHASE1_SCOREBOARD_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
PHASE2_RESULTS_PATH = ROOT_DIR / "outputs" / "phase2" / "spin_pilot_k200_results.json"
PHASE2_SMOKE_PATH = ROOT_DIR / "outputs" / "phase2" / "smoke_test_report.json"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"

HUBERT_CACHE = ROOT_DIR / "outputs" / "phase1" / "cache" / "hubert_l9"
PHASE2_CACHE = ROOT_DIR / "outputs" / "phase2" / "cache"
FIG_DIR = ROOT_DIR / "outputs" / "phase2" / "figures"
PACKET_PATH = ROOT_DIR / "Docs" / "WORKSTATION_PROOF_PACKET.md"

CHARCOAL = "#1F2937"
SLATE = "#4B5563"
BORDER = "#D1D5DB"
ACCENT_BLUE = "#1E40AF"
GREEN = "#15803D"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
TEAL = "#0F766E"

plt.rcParams.update({
    "text.color": CHARCOAL,
    "axes.labelcolor": CHARCOAL,
    "axes.edgecolor": BORDER,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "font.size": 10,
})


def plot_fig5_before_vs_after_pca_tsne() -> Path:
    """2x2 PCA + t-SNE comparing Frozen HuBERT-L9 vs Phase 2A Spin Pilot on identical frames."""
    hub_frames = np.load(HUBERT_CACHE / "view_b_unseen_test_frames_l9.npy", mmap_mode="r")
    hub_meta = np.load(HUBERT_CACHE / "view_b_unseen_test_meta.npz", allow_pickle=False)

    spin_frames = np.load(PHASE2_CACHE / "spin_k200_test_frames.npy", mmap_mode="r")
    spin_meta = np.load(PHASE2_CACHE / "spin_k200_test_meta.npz", allow_pickle=False)

    assert len(hub_frames) == len(spin_frames), "Frame alignment mismatch between HuBERT-L9 and Spin Pilot"
    offsets = hub_meta["offsets"]
    spk_per_utt = hub_meta["speaker_ids"]
    phones_flat = hub_meta["phones_flat"]

    npz_align = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    vocab = [str(x) for x in npz_align["base_phone_vocab"].tolist()]

    spks_flat = np.concatenate([
        np.full(int(offsets[i + 1] - offsets[i]), str(spk_per_utt[i]))
        for i in range(len(spk_per_utt))
    ])

    non_sil = phones_flat != 0
    ph_vals, ph_counts = np.unique(phones_flat[non_sil], return_counts=True)
    top_phones = ph_vals[np.argsort(-ph_counts)[:8]]
    spk_vals, spk_counts = np.unique(spks_flat[non_sil], return_counts=True)
    top_spks = spk_vals[np.argsort(-spk_counts)[:6]]

    cand_idx = np.where(np.isin(phones_flat, top_phones) & np.isin(spks_flat, top_spks))[0]
    rng = np.random.default_rng(42)
    sample_size = min(3600, len(cand_idx))
    chosen = np.sort(rng.choice(cand_idx, size=sample_size, replace=False))

    X_hub = np.asarray(hub_frames[chosen], dtype=np.float32)
    X_spin = np.asarray(spin_frames[chosen], dtype=np.float32)
    y_ph = phones_flat[chosen]
    y_spk = spks_flat[chosen]

    tsne_hub = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(
        PCA(n_components=50, random_state=42).fit_transform(X_hub)
    )
    tsne_spin = TSNE(n_components=2, perplexity=35.0, random_state=42, init="pca").fit_transform(
        PCA(n_components=50, random_state=42).fit_transform(X_spin)
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.4))
    ph_cmap = plt.get_cmap("tab10")
    spk_cmap = plt.get_cmap("Dark2")

    for row_idx, (proj, lbl) in enumerate([
        (tsne_hub, "Frozen HuBERT-base L9 (768-D -> t-SNE)"),
        (tsne_spin, "Phase 2A Spin Pilot L10-11 (256-D -> t-SNE)"),
    ]):
        for p_i, p_id in enumerate(top_phones):
            m = y_ph == p_id
            axes[row_idx, 0].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.65, color=ph_cmap(p_i), label=vocab[int(p_id)])
        axes[row_idx, 0].set_title(f"{lbl} — Base Phoneme")
        axes[row_idx, 0].grid(True, linestyle=":", alpha=0.4)
        if row_idx == 0:
            axes[row_idx, 0].legend(loc="best", markerscale=2.2, fontsize=8, ncol=2)

        for s_i, s_id in enumerate(top_spks):
            m = y_spk == s_id
            axes[row_idx, 1].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.65, color=spk_cmap(s_i), label=f"Spk {s_id}")
        axes[row_idx, 1].set_title(f"{lbl} — Unseen Speaker ID")
        axes[row_idx, 1].grid(True, linestyle=":", alpha=0.4)
        if row_idx == 0:
            axes[row_idx, 1].legend(loc="best", markerscale=2.2, fontsize=8, ncol=2)

    fig.suptitle(
        f"Before vs. After Spin Adaptation ({sample_size} Identical Unseen-Speaker Speech Frames)\n"
        "Qualitative 2D intuition; all metrics computed in full high-dimensional space",
        fontsize=12.5,
        fontweight="bold",
        color=CHARCOAL,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = FIG_DIR / "fig5_before_vs_after_pca_tsne.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig6_frontier_shift(sb: dict[str, Any], pilot: dict[str, Any]) -> Path:
    """Plot Phase 1 baselines vs Phase 2A Spin Pilot K=200 shift on Purity vs Leakage frontier."""
    models = sb["models"]
    sm = pilot["stage1_metrics"]
    spin_pnmi = sm["gate3_phonetic_grouping"]["pnmi"]
    spin_mlp = sm["gate2_speaker_erasure"]["mlp_probe_accuracy"] * 100.0
    spin_eer = sm["gate2_speaker_erasure"]["verification_eer_pct"]

    chance = sb["delta_summary"]["uniform_chance_floor_pct"]
    oracle_mlp = sb["delta_summary"]["oracle_mlp_probe_pct"]

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    hub200 = None
    for row in models:
        name = row["model"]
        color = SLATE
        if "Oracle" in name:
            color = GREEN
        elif "EnCodec" in name:
            color = CRIMSON
        elif "Mimi" in name:
            color = PURPLE
        elif "HuBERT" in name:
            color = ACCENT_BLUE
        elif "WavLM" in name:
            color = TEAL

        if name == "HuBERT-base L9 k-means (K=200)":
            hub200 = row
        ax.scatter(row["mlp_probe_pct"], row["pnmi"], c=color, s=85, alpha=0.85, zorder=3)
        short = (
            name.replace("HuBERT-base L9 k-means ", "HuBERT ")
            .replace("WavLM-base+ L11 k-means ", "WavLM ")
            .replace("EnCodec 24 kHz RVQ-1", "EnCodec RVQ-1")
            .replace("Kyutai Mimi L1", "Mimi L1")
            .replace("Oracle Phoneme Floor", "Oracle (K=41)")
        )
        ax.annotate(short, (row["mlp_probe_pct"], row["pnmi"]), xytext=(5, 4), textcoords="offset points", fontsize=8.2)

    ax.scatter(spin_mlp, spin_pnmi, c="#D97706", marker="*", s=260, edgecolors=CHARCOAL, linewidths=0.9, zorder=5, label=f"Phase 2A Spin Pilot (K=200, EER={spin_eer:.1f}%)")
    ax.annotate(f"Spin Pilot K=200\n({spin_mlp:.1f}%, {spin_pnmi:.3f})", (spin_mlp, spin_pnmi), xytext=(8, -14), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#92400E")

    if hub200 is not None:
        ax.annotate(
            "",
            xy=(spin_mlp, spin_pnmi),
            xytext=(hub200["mlp_probe_pct"], hub200["pnmi"]),
            arrowprops=dict(arrowstyle="->", color="#D97706", lw=2.2, shrinkA=6, shrinkB=8),
            zorder=4,
        )

    ax.axvspan(0, oracle_mlp + 5.0, ymin=0.68, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax.axvline(chance, color=SLATE, linestyle="--", linewidth=1.1, label=f"Uniform Chance ({chance:.2f}%)")
    ax.axvline(oracle_mlp, color=GREEN, linestyle=":", linewidth=1.3, label=f"Oracle Text Floor ({oracle_mlp:.2f}%)")

    ax.set_xlim(0, 105)
    ax.set_ylim(0, 1.07)
    ax.set_xlabel("Unseen-Speaker MLP Probe Accuracy (%)  [Lower = Better Erasure]")
    ax.set_ylabel("Phone-Normalized Mutual Information (PNMI)  [Higher = Better]")
    ax.set_title("Phase 2A Frontier Shift: Frozen HuBERT-L9 (K=200) → Spin Pilot (K=200)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()

    out_path = FIG_DIR / "fig6_phase2_frontier_shift.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def write_workstation_proof_packet(sb: dict[str, Any], smoke: dict[str, Any], pilot: dict[str, Any]) -> None:
    """Write Docs/WORKSTATION_PROOF_PACKET.md summarizing Phase 1 vs Phase 2A and workstation scaling plan."""
    sm = pilot["stage1_metrics"]
    g1, g2, g3, g4 = (
        sm["gate1_zero_overlap"],
        sm["gate2_speaker_erasure"],
        sm["gate3_phonetic_grouping"],
        sm["gate4_codebook_health"],
    )
    spin_row = {
        "model": "Phase 2A Spin Pilot (K=200)",
        "k": 200,
        "frame_rate_hz": 50.0,
        "zero_overlap_verified": g1["zero_overlap_verified"],
        "linear_probe_pct": round(g2["linear_probe_accuracy"] * 100.0, 2),
        "mlp_probe_pct": round(g2["mlp_probe_accuracy"] * 100.0, 2),
        "delta_nl_l_pct": round(g2["nonlinear_minus_linear_gap"] * 100.0, 2),
        "verification_eer_pct": round(g2["verification_eer_pct"], 2),
        "norm_cond_speaker_entropy": round(g2["normalized_conditional_speaker_entropy"], 4),
        "pnmi": round(g3["pnmi"], 4),
        "phone_purity": round(g3["phone_purity"], 4),
        "cluster_purity": round(g3["cluster_purity"], 4),
        "ami": round(g3["ami"], 4),
        "ari": round(g3["ari"], 4),
        "within_abx_pct": round(g3["within_speaker_abx_error"] * 100.0, 2),
        "across_abx_pct": round(g3["across_speaker_abx_error"] * 100.0, 2),
        "delta_abx_pct": round(g3["abx_speaker_drift_gap"] * 100.0, 2),
        "active_utilization_pct": round(g4["active_utilization_pct"], 2),
        "normalized_perplexity": round(g4["normalized_perplexity"], 4),
        "effective_rank": round(g4["effective_rank"], 2),
        "raw_bitrate_bps": round(g4["raw_bitrate_bps"], 2),
        "dedup_bitrate_bps": round(g4["deduplicated_bitrate_bps"], 2),
    }

    hub200 = next(r for r in sb["models"] if r["model"] == "HuBERT-base L9 k-means (K=200)")
    oracle = sb["models"][0]

    lines = [
        "# Workstation Proof Packet — Phase 1 Baselines vs. Phase 2A Spin Pilot",
        "",
        "- **Evaluation Set:** `LibriSpeech dev-clean` `View B` `unseen_test` (`24` unseen speakers, `1,584` utterances; uniform chance floor `4.17%`)",
        f"- **Device:** `{pilot['device']}` (`{pilot['device_name']}`)",
        "",
        "## 1. Full Phase 1 vs. Phase 2A Side-by-Side Scoreboard",
        "",
        "| Model | K | Hz | G1 | Lin % | MLP % | ΔNL-L % | EER % | Norm H(S\|C) | PNMI | Ph Pur | Cl Pur | AMI | ARI | ABX-W % | ABX-A % | ΔABX % | Util % | Norm PPL | eRank | Raw bps | Dedup bps |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sb["models"] + [spin_row]:
        erank_str = f"{r['effective_rank']:.2f}" if r["effective_rank"] is not None else "—"
        lines.append(
            f"| {r['model']} | {r['k']} | {r['frame_rate_hz']:.1f} | {r['zero_overlap_verified']} | "
            f"{r['linear_probe_pct']:.2f} | {r['mlp_probe_pct']:.2f} | {r['delta_nl_l_pct']:+.2f} | "
            f"{r['verification_eer_pct']:.2f} | {r['norm_cond_speaker_entropy']:.4f} | {r['pnmi']:.4f} | "
            f"{r['phone_purity']:.4f} | {r['cluster_purity']:.4f} | {r['ami']:.4f} | {r['ari']:.4f} | "
            f"{r['within_abx_pct']:.2f} | {r['across_abx_pct']:.2f} | {r['delta_abx_pct']:+.2f} | "
            f"{r['active_utilization_pct']:.2f} | {r['normalized_perplexity']:.4f} | {erank_str} | "
            f"{r['raw_bitrate_bps']:.1f} | {r['dedup_bitrate_bps']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Exact Phase 2A Deltas vs. Frozen HuBERT-L9 (`K=200`) & Oracle Floor",
        "",
        f"- **Linear Speaker Probe:** `{spin_row['linear_probe_pct']:.2f}%` vs. HuBERT-L9 K=200 `{hub200['linear_probe_pct']:.2f}%` (**{spin_row['linear_probe_pct'] - hub200['linear_probe_pct']:+.2f} pp**; Oracle floor `{oracle['linear_probe_pct']:.2f}%`)",
        f"- **MLP Speaker Probe:** `{spin_row['mlp_probe_pct']:.2f}%` vs. HuBERT-L9 K=200 `{hub200['mlp_probe_pct']:.2f}%` (**{spin_row['mlp_probe_pct'] - hub200['mlp_probe_pct']:+.2f} pp**; Oracle floor `{oracle['mlp_probe_pct']:.2f}%`)",
        f"- **Verification EER:** `{spin_row['verification_eer_pct']:.2f}%` vs. HuBERT-L9 K=200 `{hub200['verification_eer_pct']:.2f}%` (**{spin_row['verification_eer_pct'] - hub200['verification_eer_pct']:+.2f} pp**; `50%` = complete erasure)",
        f"- **PNMI:** `{spin_row['pnmi']:.4f}` vs. HuBERT-L9 K=200 `{hub200['pnmi']:.4f}` (**{spin_row['pnmi'] - hub200['pnmi']:+.4f}**)",
        f"- **Across-Speaker ABX / Drift Gap:** `{spin_row['across_abx_pct']:.2f}%` (gap `{spin_row['delta_abx_pct']:+.2f} pp`) vs. HuBERT-L9 K=200 `{hub200['across_abx_pct']:.2f}%` (gap `{hub200['delta_abx_pct']:+.2f} pp`)",
        f"- **Codebook Health:** Active Util `{spin_row['active_utilization_pct']:.2f}%`, Norm PPL `{spin_row['normalized_perplexity']:.4f}`, Effective Rank `{spin_row['effective_rank']:.2f}`, Gate 1 posterior entropy `{g1['mean_posterior_entropy_bits']:.4f} bits`, top1-top2 margin `{g1['mean_top1_top2_margin']:.4f}`.",
        "",
        "## 3. Measured Intel Arc 130T (`xpu`) Telemetry",
        "",
        f"- **Total Parameters:** `{pilot['total_params']:,}` | **Trainable Parameters:** `{pilot['trainable_params']:,}` (`{pilot['trainable_pct']}%`: Layers 10–11 + 256-D head + K=200 prototypes)",
        f"- **Smoke Test (8-clip batch, 30 steps):** loss `{smoke['overfit_loss_start']}` → `{smoke['overfit_loss_end']}`, util `{smoke['overfit_active_utilization']*100:.1f}%`, `{smoke['sec_per_step_8utts']} s/step`, peak `{smoke['peak_device_mb']} MB`",
        f"- **Pilot Training:** `{pilot['steps_completed']}/{pilot['target_steps']}` steps (`batch_size={pilot['batch_size']}`), `{pilot['train_runtime_sec']} s` total (`{pilot['sec_per_step']} s/step`), peak device memory `{pilot['peak_device_mb']} MB`, loss `{pilot['loss_initial_50']}` → `{pilot['loss_final_50']}`.",
        "",
        "## 4. Projected Workstation Scaling Plan (Phase 3 — VCTK + MRT Parallel Rhyme-Anchored Training)",
        "",
        f"- On this laptop's Intel Arc 130T (`batch_size={pilot['batch_size']}`), throughput was `{pilot['sec_per_step']} s/step` (`~{pilot['steps_completed'] / max(1e-3, pilot['train_runtime_sec']/3600):.0f} steps/hour`).",
        "- On a college HP workstation Ada-generation GPU (e.g., RTX 4000/4500/5000 Ada or RTX 4070–4090 with `bf16`/`fp16` Tensor Cores and `batch_size=32–64`), batched HuBERT forward/backward yields an estimated **10–20× speedup**, enabling full 10k–20k step runs across VCTK (~44 hours, 108 speakers) + MRT rhyming minimal pairs within **1–2 hours**.",
        "- **Go / No-Go Gate for Phase 3:** Proceed to full VCTK + MRT parallel training once raw MRT WAVs are staged in `data/raw/mrt/` and MFA/VCTK ingestion runs on the workstation.",
    ])
    PACKET_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sb = json.loads(PHASE1_SCOREBOARD_PATH.read_text(encoding="utf-8"))
    smoke = json.loads(PHASE2_SMOKE_PATH.read_text(encoding="utf-8"))
    pilot = json.loads(PHASE2_RESULTS_PATH.read_text(encoding="utf-8"))

    f5 = plot_fig5_before_vs_after_pca_tsne()
    f6 = plot_fig6_frontier_shift(sb, pilot)
    write_workstation_proof_packet(sb, smoke, pilot)
    print("GENERATED_FIG5:", f5)
    print("GENERATED_FIG6:", f6)
    print("WROTE_PACKET:", PACKET_PATH)


if __name__ == "__main__":
    main()
