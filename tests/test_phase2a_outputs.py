"""Verification tests for Phase 2A Spin pilot smoke test, results, and proof figures."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SMOKE_JSON = ROOT_DIR / "outputs" / "phase2" / "smoke_test_report.json"
PILOT_JSON = ROOT_DIR / "outputs" / "phase2" / "spin_pilot_k200_results.json"
FIG5 = ROOT_DIR / "outputs" / "phase2" / "figures" / "fig5_before_vs_after_pca_tsne.png"
FIG6 = ROOT_DIR / "outputs" / "phase2" / "figures" / "fig6_phase2_frontier_shift.png"
PACKET_MD = ROOT_DIR / "Docs" / "WORKSTATION_PROOF_PACKET.md"


def _assert_finite(obj: object, prefix: str = "") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite value at {prefix}: {obj}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{prefix}[{i}]")


def test_phase2a_smoke_pilot_and_artifacts() -> None:
    """Assert Phase 2A smoke report, pilot results, figures, and proof packet are valid."""
    for p in (SMOKE_JSON, PILOT_JSON, FIG5, FIG6, PACKET_MD):
        assert p.exists(), f"Missing Phase 2A artifact: {p}"

    smoke = json.loads(SMOKE_JSON.read_text(encoding="utf-8"))
    pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
    _assert_finite(smoke, "smoke")
    _assert_finite(pilot, "pilot")

    assert smoke["reloaded_zero_overlap_verified"] is True
    assert smoke["overfit_loss_end"] < smoke["overfit_loss_start"]
    assert smoke["overfit_active_utilization"] > 0.50

    sm = pilot["stage1_metrics"]
    assert sm["gate1_zero_overlap"]["zero_overlap_verified"] is True
    assert sm["gate1_zero_overlap"]["mean_posterior_entropy_bits"] is not None
    assert sm["gate1_zero_overlap"]["mean_top1_top2_margin"] is not None
    assert sm["gate2_speaker_erasure"]["n_test_speakers"] == 24
    assert sm["gate2_speaker_erasure"]["n_test_utterances"] == 1584
    assert sm["gate4_codebook_health"]["num_clusters"] == 200
    assert sm["gate4_codebook_health"]["effective_rank"] is not None
