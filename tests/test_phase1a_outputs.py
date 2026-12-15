"""Verification tests for Phase 1A frozen baseline outputs and scoreboard."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
HUBERT_JSON = ROOT_DIR / "outputs" / "phase1" / "hubert_l9_kmeans_results.json"
ENCODEC_JSON = ROOT_DIR / "outputs" / "phase1" / "encodec_rvq1_results.json"
SCOREBOARD_JSON = ROOT_DIR / "outputs" / "phase1" / "phase1a_scoreboard.json"


def _assert_all_numbers_finite(obj: object, prefix: str = "") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite value at {prefix}: {obj}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{prefix}[{i}]")


def test_phase1a_jsons_exist_and_valid() -> None:
    """Assert HuBERT, EnCodec, and scoreboard JSONs exist, are finite, and pass Gate 1."""
    for path in (HUBERT_JSON, ENCODEC_JSON, SCOREBOARD_JSON):
        assert path.exists(), f"Missing Phase 1A output: {path}"

    hub = json.loads(HUBERT_JSON.read_text(encoding="utf-8"))
    enc = json.loads(ENCODEC_JSON.read_text(encoding="utf-8"))
    sb = json.loads(SCOREBOARD_JSON.read_text(encoding="utf-8"))

    _assert_all_numbers_finite(hub, "hubert")
    _assert_all_numbers_finite(enc, "encodec")
    _assert_all_numbers_finite(sb, "scoreboard")

    assert hub["fit_split"]["n_speakers"] == 16
    assert hub["fit_split"]["n_utterances"] == 1119
    assert hub["unseen_test_split"]["n_speakers"] == 24
    assert hub["unseen_test_split"]["n_utterances"] == 1584

    for k_str in ("100", "200", "500"):
        m = hub["results_by_k"][k_str]["stage1_metrics"]
        assert m["gate1_zero_overlap"]["zero_overlap_verified"] is True
        assert m["gate2_speaker_erasure"]["n_test_speakers"] == 24
        assert m["gate2_speaker_erasure"]["n_test_utterances"] == 1584
        assert m["gate4_codebook_health"]["effective_rank"] is not None

    em = enc["stage1_metrics"]
    assert em["gate1_zero_overlap"]["zero_overlap_verified"] is True
    assert em["gate2_speaker_erasure"]["n_test_speakers"] == 24
    assert em["gate2_speaker_erasure"]["n_test_utterances"] == 1584
    assert em["gate4_codebook_health"]["effective_rank"] is not None

    assert len(sb["models"]) == 5
    for row in sb["models"]:
        assert row["zero_overlap_verified"] is True
        assert row["n_test_speakers"] == 24
        assert row["n_test_utterances"] == 1584
