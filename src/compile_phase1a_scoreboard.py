"""Compile unified Phase 1A scoreboard JSON and Markdown log."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
PHASE0_AUDIT_PATH = ROOT_DIR / "outputs" / "phase0" / "phase0_audit.json"
HUBERT_RESULTS_PATH = ROOT_DIR / "outputs" / "phase1" / "hubert_l9_kmeans_results.json"
ENCODEC_RESULTS_PATH = ROOT_DIR / "outputs" / "phase1" / "encodec_rvq1_results.json"
SCOREBOARD_JSON_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1a_scoreboard.json"
PHASE1A_LOG_PATH = ROOT_DIR / "Docs" / "PHASE1A_LOG.md"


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


def compile_scoreboard() -> dict[str, Any]:
    """Read Phase 0 + Phase 1A outputs and generate scoreboard JSON and Docs/PHASE1A_LOG.md."""
    p0 = json.loads(PHASE0_AUDIT_PATH.read_text(encoding="utf-8"))
    hub = json.loads(HUBERT_RESULTS_PATH.read_text(encoding="utf-8"))
    enc = json.loads(ENCODEC_RESULTS_PATH.read_text(encoding="utf-8"))

    rows = [
        _flatten_row("Oracle Phoneme Floor", 50.0, p0["oracle_smoke_check_view_b"]),
        _flatten_row("EnCodec 24 kHz RVQ-1", enc["frame_rate_hz"], enc["stage1_metrics"]),
    ]
    for k_str in ("100", "200", "500"):
        rows.append(
            _flatten_row(
                f"HuBERT-base L9 k-means (K={k_str})",
                hub["frame_rate_hz"],
                hub["results_by_k"][k_str]["stage1_metrics"],
            )
        )

    oracle = rows[0]
    encodec = rows[1]
    best_hubert_pnmi = max(rows[2:], key=lambda r: r["pnmi"])
    worst_hubert_leak = max(rows[2:], key=lambda r: r["mlp_probe_pct"])

    delta_summary = {
        "uniform_chance_floor_pct": round(100.0 / 24.0, 2),
        "oracle_linear_probe_pct": oracle["linear_probe_pct"],
        "oracle_mlp_probe_pct": oracle["mlp_probe_pct"],
        "encodec_vs_oracle_linear_gap_pct": round(encodec["linear_probe_pct"] - oracle["linear_probe_pct"], 2),
        "encodec_vs_oracle_mlp_gap_pct": round(encodec["mlp_probe_pct"] - oracle["mlp_probe_pct"], 2),
        "encodec_vs_oracle_pnmi_gap": round(encodec["pnmi"] - oracle["pnmi"], 4),
        "hubert_max_mlp_probe_model": worst_hubert_leak["model"],
        "hubert_max_mlp_vs_oracle_gap_pct": round(worst_hubert_leak["mlp_probe_pct"] - oracle["mlp_probe_pct"], 2),
        "hubert_best_pnmi_model": best_hubert_pnmi["model"],
        "hubert_best_pnmi_vs_oracle_gap": round(best_hubert_pnmi["pnmi"] - oracle["pnmi"], 4),
    }

    scoreboard = {
        "eval_split": "View B unseen_test (24 speakers, 1,584 utterances)",
        "hardware": {
            "hubert_device": hub["device"],
            "hubert_device_name": hub["device_name"],
            "hubert_fit_extraction_sec": hub["fit_split"]["extraction_sec"],
            "hubert_test_extraction_sec": hub["unseen_test_split"]["extraction_sec"],
            "hubert_total_runtime_sec": hub["total_runtime_sec"],
            "encodec_device": enc["device"],
            "encodec_device_name": enc["device_name"],
            "encodec_extraction_sec": enc["unseen_test_split"]["extraction_sec"],
            "encodec_total_runtime_sec": enc["total_runtime_sec"],
        },
        "models": rows,
        "delta_summary": delta_summary,
    }

    SCOREBOARD_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCOREBOARD_JSON_PATH.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

    # Build concise Markdown report
    lines = [
        "# Phase 1 (Part A) — Frozen Baseline Audit Log",
        "",
        "- **Evaluation Split:** `View B` `unseen_test` (`24` unseen speakers, `1,584` utterances; uniform chance floor `4.17%`)",
        f"- **HuBERT-base L9 Device & Runtime:** `{hub['device']}` (`{hub['device_name']}`), fit extract `{hub['fit_split']['extraction_sec']}s`, test extract `{hub['unseen_test_split']['extraction_sec']}s`, total (with K=100/200/500 k-means + eval) `{hub['total_runtime_sec']}s`",
        f"- **EnCodec 24 kHz RVQ-1 Device & Runtime:** `{enc['device']}` (`{enc['device_name']}`), test extract `{enc['unseen_test_split']['extraction_sec']}s`, total `{enc['total_runtime_sec']}s`",
        "",
        "## 1. Side-by-Side 4-Gate Scoreboard",
        "",
        "| Model | K | Hz | G1 Disjoint | Lin Spk % | MLP Spk % | ΔNL-L % | Lin Sel % | MLP Sel % | EER % | Norm H(S\|C) | PNMI | Ph Pur | Cl Pur | AMI | ARI | ABX-W % | ABX-A % | ΔABX % | Util % | Norm PPL | eRank | Raw bps | Dedup bps |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        erank_str = f"{r['effective_rank']:.2f}" if r["effective_rank"] is not None else "—"
        lines.append(
            f"| {r['model']} | {r['k']} | {r['frame_rate_hz']:.0f} | {r['zero_overlap_verified']} | "
            f"{r['linear_probe_pct']:.2f} | {r['mlp_probe_pct']:.2f} | {r['delta_nl_l_pct']:+.2f} | "
            f"{r['linear_selectivity_pct']:+.2f} | {r['mlp_selectivity_pct']:+.2f} | {r['verification_eer_pct']:.2f} | "
            f"{r['norm_cond_speaker_entropy']:.4f} | {r['pnmi']:.4f} | {r['phone_purity']:.4f} | "
            f"{r['cluster_purity']:.4f} | {r['ami']:.4f} | {r['ari']:.4f} | "
            f"{r['within_abx_pct']:.2f} | {r['across_abx_pct']:.2f} | {r['delta_abx_pct']:+.2f} | "
            f"{r['active_utilization_pct']:.2f} | {r['normalized_perplexity']:.4f} | {erank_str} | "
            f"{r['raw_bitrate_bps']:.1f} | {r['dedup_bitrate_bps']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Factual Delta Summary vs. Oracle Phoneme Floor",
        "",
        f"- **Oracle Phoneme Floor (`K=41`):** Linear speaker probe = `{oracle['linear_probe_pct']:.2f}%`, MLP = `{oracle['mlp_probe_pct']:.2f}%`, EER = `{oracle['verification_eer_pct']:.2f}%`, PNMI = `{oracle['pnmi']:.4f}`.",
        f"- **EnCodec 24 kHz RVQ-1 (`K=1024`, 75 Hz):** Leaks `+{delta_summary['encodec_vs_oracle_linear_gap_pct']:.2f}` percentage points (linear) and `+{delta_summary['encodec_vs_oracle_mlp_gap_pct']:.2f}` pp (MLP) above the Oracle text-passage floor, with PNMI `{encodec['pnmi']:.4f}` (`{delta_summary['encodec_vs_oracle_pnmi_gap']:+.4f}` vs. Oracle) and verification EER `{encodec['verification_eer_pct']:.2f}%`.",
        f"- **HuBERT-base L9 k-means (`K=100, 200, 500`):** Highest speaker leakage occurs at `{delta_summary['hubert_max_mlp_probe_model']}` (`{worst_hubert_leak['mlp_probe_pct']:.2f}%` MLP, `+{delta_summary['hubert_max_mlp_vs_oracle_gap_pct']:.2f}` pp above Oracle), while best phonetic purity occurs at `{delta_summary['hubert_best_pnmi_model']}` (PNMI `{best_hubert_pnmi['pnmi']:.4f}`, `{delta_summary['hubert_best_pnmi_vs_oracle_gap']:+.4f}` vs. Oracle).",
    ])

    PHASE1A_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return scoreboard


if __name__ == "__main__":
    sb = compile_scoreboard()
    print("SCOREBOARD_SAVED:", SCOREBOARD_JSON_PATH)
    print("DELTA_SUMMARY:", json.dumps(sb["delta_summary"]))
