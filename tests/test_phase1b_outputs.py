"""Verification tests for Phase 1B outputs (WavLM, Mimi, and full scoreboard)."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
WAVLM_JSON = ROOT_DIR / "outputs" / "phase1" / "wavlm_l11_kmeans_results.json"
MIMI_JSON = ROOT_DIR / "outputs" / "phase1" / "mimi_l1_results.json"
FULL_SCOREBOARD_JSON = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"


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


def test_phase1b_outputs_and_scoreboard() -> None:
    """Verify WavLM-L11, Mimi L1, and 9-row full Phase 1 scoreboard integrity."""
    for path in (WAVLM_JSON, MIMI_JSON, FULL_SCOREBOARD_JSON):
        assert path.exists(), f"Missing Phase 1B output: {path}"

    wav = json.loads(WAVLM_JSON.read_text(encoding="utf-8"))
    mimi = json.loads(MIMI_JSON.read_text(encoding="utf-8"))
    sb = json.loads(FULL_SCOREBOARD_JSON.read_text(encoding="utf-8"))

    _assert_finite(wav, "wavlm")
    _assert_finite(mimi, "mimi")
    _assert_finite(sb, "full_scoreboard")

    assert wav["fit_split"]["n_speakers"] == 16
    assert wav["fit_split"]["n_utterances"] == 1119
    assert wav["unseen_test_split"]["n_speakers"] == 24
    assert wav["unseen_test_split"]["n_utterances"] == 1584

    for k_str in ("100", "200", "500"):
        m = wav["results_by_k"][k_str]["stage1_metrics"]
        assert m["gate1_zero_overlap"]["zero_overlap_verified"] is True
        assert m["gate2_speaker_erasure"]["n_test_speakers"] == 24
        assert m["gate4_codebook_health"]["effective_rank"] is not None

    mm = mimi["stage1_metrics"]
    assert mm["gate1_zero_overlap"]["zero_overlap_verified"] is True
    assert mm["gate2_speaker_erasure"]["n_test_speakers"] == 24
    assert mm["gate2_speaker_erasure"]["n_test_utterances"] == 1584

    # Oracle + EnCodec + Mimi + 3x HuBERT + 3x WavLM = 9 rows
    assert len(sb["models"]) == 9
    for row in sb["models"]:
        assert row["zero_overlap_verified"] is True
        assert row["n_test_speakers"] == 24
        assert row["n_test_utterances"] == 1584
