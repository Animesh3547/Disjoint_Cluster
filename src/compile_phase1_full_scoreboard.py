"""Compile full Phase 1 (4-model) scoreboard JSON and Docs/PHASE1B_LOG.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
PHASE0_AUDIT_PATH = ROOT_DIR / "outputs" / "phase0" / "phase0_audit.json"
HUBERT_PATH = ROOT_DIR / "outputs" / "phase1" / "hubert_l9_kmeans_results.json"
ENCODEC_PATH = ROOT_DIR / "outputs" / "phase1" / "encodec_rvq1_results.json"
WAVLM_PATH = ROOT_DIR / "outputs" / "phase1" / "wavlm_l11_kmeans_results.json"
MIMI_PATH = ROOT_DIR / "outputs" / "phase1" / "mimi_l1_results.json"

FULL_SCOREBOARD_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
PHASE1B_LOG_PATH = ROOT_DIR / "Docs" / "PHASE1B_LOG.md"


def _flatten_row(name: str, frame_rate_hz: float, stage1: dict[str, Any]) -> dict[str, Any]:
    g1 = stage1["gate1_zero_overlap"]
    g2 = stage1["gate2_speaker_erasure"]
    g3 = stage1["gate3_phonetic_grouping"]
    g4 = stage1["gate4_codebook_health"]
    return {
        "model": name,
        "k": g4["num_clusters"],
        "frame_rate_hz": frame_rate_hz,
        "n_test_speakers": g2["n_test_speakers"],
        "n_test_utterances": g2["n_test_utterances"],
        "zero_overlap_verified": g1["zero_overlap_verified"],
        "linear_probe_pct": round(g2["linear_probe_accuracy"] * 100.0, 2),
        "mlp_probe_pct": round(g2["mlp_probe_accuracy"] * 100.0, 2),
        "delta_nl_l_pct": round(g2["nonlinear_minus_linear_gap"] * 100.0, 2),
        "linear_selectivity_pct": round(g2["linear_selectivity"] * 100.0, 2),
        "mlp_selectivity_pct": round(g2["mlp_selectivity"] * 100.0, 2),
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
        "effective_rank": round(g4["effective_rank"], 2) if g4["effective_rank"] is not None else None,
        "raw_bitrate_bps": round(g4["raw_bitrate_bps"], 2),
        "dedup_bitrate_bps": round(g4["deduplicated_bitrate_bps"], 2),
    }


def compile_full_scoreboard() -> dict[str, Any]:
    """Combine Oracle + EnCodec + HuBERT + WavLM + Mimi into full Phase 1 scoreboard."""
    p0 = json.loads(PHASE0_AUDIT_PATH.read_text(encoding="utf-8"))
    enc = json.loads(ENCODEC_PATH.read_text(encoding="utf-8"))
    hub = json.loads(HUBERT_PATH.read_text(encoding="utf-8"))
    wav = json.loads(WAVLM_PATH.read_text(encoding="utf-8"))
    mimi = json.loads(MIMI_PATH.read_text(encoding="utf-8"))

    rows = [
        _flatten_row("Oracle Phoneme Floor", 50.0, p0["oracle_smoke_check_view_b"]),
        _flatten_row("EnCodec 24 kHz RVQ-1", enc["frame_rate_hz"], enc["stage1_metrics"]),
        _flatten_row("Kyutai Mimi L1", mimi["frame_rate_hz"], mimi["stage1_metrics"]),
    ]
    for k_str in ("100", "200", "500"):
        rows.append(
            _flatten_row(
                f"HuBERT-base L9 k-means (K={k_str})",
                hub["frame_rate_hz"],
                hub["results_by_k"][k_str]["stage1_metrics"],
            )
        )
    for k_str in ("100", "200", "500"):
        rows.append(
            _flatten_row(
                f"WavLM-base+ L11 k-means (K={k_str})",
                wav["frame_rate_hz"],
                wav["results_by_k"][k_str]["stage1_metrics"],
            )
        )

    oracle = rows[0]
    best_frozen_pnmi = max(rows[1:], key=lambda r: r["pnmi"])
    lowest_frozen_leak = min(rows[1:], key=lambda r: r["mlp_probe_pct"])
    highest_frozen_leak = max(rows[1:], key=lambda r: r["mlp_probe_pct"])

    delta_summary = {
        "uniform_chance_floor_pct": round(100.0 / 24.0, 2),
        "oracle_mlp_probe_pct": oracle["mlp_probe_pct"],
        "best_frozen_pnmi_model": best_frozen_pnmi["model"],
        "best_frozen_pnmi": best_frozen_pnmi["pnmi"],
        "lowest_frozen_mlp_leak_model": lowest_frozen_leak["model"],
        "lowest_frozen_mlp_leak_pct": lowest_frozen_leak["mlp_probe_pct"],
        "highest_frozen_mlp_leak_model": highest_frozen_leak["model"],
        "highest_frozen_mlp_leak_pct": highest_frozen_leak["mlp_probe_pct"],
    }

    scoreboard = {
        "eval_split": "View B unseen_test (24 speakers, 1,584 utterances)",
        "hardware": {
            "hubert": {"device": hub["device"], "device_name": hub["device_name"], "runtime_sec": hub["total_runtime_sec"]},
            "encodec": {"device": enc["device"], "device_name": enc["device_name"], "runtime_sec": enc["total_runtime_sec"]},
            "wavlm": {"device": wav["device"], "device_name": wav["device_name"], "runtime_sec": wav["total_runtime_sec"]},
            "mimi": {"device": mimi["device"], "device_name": mimi["device_name"], "runtime_sec": mimi["total_runtime_sec"]},
        },
        "models": rows,
        "delta_summary": delta_summary,
    }

    FULL_SCOREBOARD_PATH.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

    lines = [
        "# Phase 1 (Part B) — Full 4-Model Frozen Baseline Scoreboard",
        "",
        "- **Evaluation Split:** `View B` `unseen_test` (`24` unseen speakers, `1,584` utterances; uniform chance floor `4.17%`)",
        f"- **WavLM-base+ L11:** `{wav['device']}` (`{wav['device_name']}`), total runtime `{wav['total_runtime_sec']}s`",
        f"- **Kyutai Mimi L1:** `{mimi['device']}` (`{mimi['device_name']}`), total runtime `{mimi['total_runtime_sec']}s`",
        "",
        "| Model | K | Hz | G1 | Lin % | MLP % | ΔNL-L % | EER % | Norm H(S\|C) | PNMI | Ph Pur | Cl Pur | AMI | ARI | ABX-W % | ABX-A % | ΔABX % | Util % | Norm PPL | eRank | Raw bps | Dedup bps |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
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
        "## Key Findings",
        f"- **Best Frozen Phonetic Purity:** `{delta_summary['best_frozen_pnmi_model']}` (`PNMI = {delta_summary['best_frozen_pnmi']:.4f}`).",
        f"- **Lowest Frozen Speaker Leakage:** `{delta_summary['lowest_frozen_mlp_leak_model']}` (`MLP = {delta_summary['lowest_frozen_mlp_leak_pct']:.2f}%` vs. Oracle `{oracle['mlp_probe_pct']:.2f}%`).",
        f"- **Highest Frozen Speaker Leakage:** `{delta_summary['highest_frozen_mlp_leak_model']}` (`MLP = {delta_summary['highest_frozen_mlp_leak_pct']:.2f}%`).",
    ])
    PHASE1B_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return scoreboard


if __name__ == "__main__":
    sb = compile_full_scoreboard()
    print("FULL_SCOREBOARD_SAVED:", FULL_SCOREBOARD_PATH)
    print("DELTA:", json.dumps(sb["delta_summary"]))
