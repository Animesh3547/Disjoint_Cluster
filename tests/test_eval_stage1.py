"""Deterministic unit tests for the 4-gate Stage 1 evaluation harness (seed=42)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_stage1 import (
    evaluate_gate1_zero_overlap,
    evaluate_gate4_codebook_health,
    evaluate_stage1,
)


def _make_synthetic_corpus(
    n_speakers: int = 5,
    utts_per_speaker: int = 10,
    n_phones: int = 10,
    frames_per_utt: int = 50,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[str]]:
    """Generate deterministic synthetic phone sequences across N speakers."""
    rng = np.random.default_rng(seed)
    phone_sequences: list[np.ndarray] = []
    speaker_ids: list[str] = []
    seg_len = 5
    n_segs = frames_per_utt // seg_len

    for spk_idx in range(n_speakers):
        spk_name = f"spk_{spk_idx:02d}"
        for _ in range(utts_per_speaker):
            chosen_phones = rng.integers(0, n_phones, size=n_segs)
            seq = np.repeat(chosen_phones, seg_len)
            phone_sequences.append(seq)
            speaker_ids.append(spk_name)

    return phone_sequences, speaker_ids


def test_1_oracle_phoneme_ids() -> None:
    """Oracle phoneme IDs yield 0% overlap and 1.0 on PNMI, AMI, ARI, and purities."""
    phone_seqs, speaker_ids = _make_synthetic_corpus(
        n_speakers=5, utts_per_speaker=10, n_phones=12, frames_per_utt=50, seed=42
    )
    cluster_seqs = [seq.copy() for seq in phone_seqs]
    report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=12,
        seed=42,
    )

    # Ensure entire report is JSON-serializable
    json.dumps(report)

    g1 = report["gate1_zero_overlap"]
    assert g1["zero_overlap_verified"] is True
    assert g1["overlap_rate"] == 0.0
    assert g1["multi_cluster_frames"] == 0
    assert g1["invalid_or_null_frames"] == 0

    g3 = report["gate3_phonetic_grouping"]
    assert g3["pnmi"] == pytest.approx(1.0, abs=1e-6)
    assert g3["ami"] == pytest.approx(1.0, abs=1e-6)
    assert g3["ari"] == pytest.approx(1.0, abs=1e-6)
    assert g3["phone_purity"] == pytest.approx(1.0, abs=1e-6)
    assert g3["cluster_purity"] == pytest.approx(1.0, abs=1e-6)
    assert g3["within_speaker_abx_error"] == pytest.approx(0.0, abs=1e-6)
    assert g3["across_speaker_abx_error"] == pytest.approx(0.0, abs=1e-6)


def test_2_collapsed_constant_codebook() -> None:
    """All-zero constant clusters trigger 1/K utilization, 0 PNMI/AMI, and 1-token/utt bitrate."""
    n_clusters = 16
    phone_seqs, speaker_ids = _make_synthetic_corpus(
        n_speakers=4, utts_per_speaker=8, n_phones=8, frames_per_utt=50, seed=42
    )
    cluster_seqs = [np.zeros_like(seq) for seq in phone_seqs]
    report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=n_clusters,
        frame_rate_hz=50.0,
        seed=42,
    )

    g3 = report["gate3_phonetic_grouping"]
    assert g3["pnmi"] == pytest.approx(0.0, abs=1e-6)
    assert g3["ami"] == pytest.approx(0.0, abs=1e-6)

    g4 = report["gate4_codebook_health"]
    assert g4["active_clusters"] == 1
    assert g4["active_utilization"] == pytest.approx(1.0 / n_clusters, abs=1e-6)
    assert g4["normalized_perplexity"] == pytest.approx(1.0 / n_clusters, abs=1e-6)
    assert g4["total_dedup_tokens"] == len(cluster_seqs)

    expected_duration_sec = (len(cluster_seqs) * 50) / 50.0
    expected_dedup_bps = (len(cluster_seqs) / expected_duration_sec) * math.log2(n_clusters)
    assert g4["deduplicated_bitrate_bps"] == pytest.approx(expected_dedup_bps, abs=1e-6)
    assert g4["raw_bitrate_bps"] == pytest.approx(50.0 * math.log2(n_clusters), abs=1e-6)


def test_3_pure_speaker_id_tokens() -> None:
    """Pure speaker-ID clusters yield ~100% probe accuracy, ~0% EER, and ~0 H(S|C)."""
    n_speakers = 6
    phone_seqs, speaker_ids = _make_synthetic_corpus(
        n_speakers=n_speakers, utts_per_speaker=10, n_phones=8, frames_per_utt=50, seed=42
    )
    spk_to_int = {f"spk_{i:02d}": i for i in range(n_speakers)}
    cluster_seqs = [
        np.full_like(seq, fill_value=spk_to_int[spk])
        for seq, spk in zip(phone_seqs, speaker_ids)
    ]

    report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=n_speakers,
        seed=42,
    )

    g2 = report["gate2_speaker_erasure"]
    assert g2["linear_probe_accuracy"] == pytest.approx(1.0, abs=1e-6)
    assert g2["mlp_probe_accuracy"] == pytest.approx(1.0, abs=1e-6)
    assert g2["verification_eer"] == pytest.approx(0.0, abs=1e-6)
    assert g2["normalized_conditional_speaker_entropy"] == pytest.approx(0.0, abs=1e-6)


def test_4_uniform_random_tokens_across_unseen_speakers() -> None:
    """Uniform random tokens yield chance-level probes, ~0 selectivity, ~50% EER, ~1.0 H(S|C)."""
    n_speakers = 5
    n_clusters = 16
    phone_seqs, speaker_ids = _make_synthetic_corpus(
        n_speakers=n_speakers, utts_per_speaker=16, n_phones=8, frames_per_utt=120, seed=42
    )
    rng = np.random.default_rng(42)
    cluster_seqs = [rng.integers(0, n_clusters, size=len(seq)) for seq in phone_seqs]

    report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=n_clusters,
        seed=42,
    )

    g2 = report["gate2_speaker_erasure"]
    chance = 1.0 / n_speakers
    assert g2["uniform_chance_floor"] == pytest.approx(chance, abs=1e-6)
    assert abs(g2["linear_probe_accuracy"] - chance) < 0.12
    assert abs(g2["mlp_selectivity"]) < 0.12
    assert abs(g2["verification_eer"] - 0.5) < 0.10
    assert g2["normalized_conditional_speaker_entropy"] > 0.95

    g4 = report["gate4_codebook_health"]
    assert g4["active_utilization"] == pytest.approx(1.0, abs=1e-6)


def test_5_low_rank_codebook_matrix() -> None:
    """Effective rank flags dimensional collapse (erank ~= 1.0) despite 100% ID usage."""
    n_clusters = 16
    dim = 32
    rng = np.random.default_rng(42)

    # 100% of cluster IDs actively assigned
    cluster_seqs = [np.arange(n_clusters, dtype=np.int64) for _ in range(4)]

    # Rank-1 centroid matrix: all centroids lie along a single direction
    base_vec = rng.normal(size=(1, dim))
    scales = np.arange(1, n_clusters + 1, dtype=np.float64)[:, None]
    rank1_centroids = scales @ base_vec

    g4 = evaluate_gate4_codebook_health(
        cluster_sequences=cluster_seqs,
        num_clusters=n_clusters,
        codebook_centroids=rank1_centroids,
    )
    assert g4["active_utilization"] == pytest.approx(1.0, abs=1e-6)
    assert g4["effective_rank"] == pytest.approx(1.0, abs=1e-6)


def test_gate1_rejects_overlap_and_computes_posteriors() -> None:
    """Gate 1 rejects multi-cluster / invalid frames and computes posterior entropy & margin."""
    with pytest.raises(ValueError, match="zero-overlap"):
        evaluate_gate1_zero_overlap(
            cluster_sequences=[[0, [1, 2], 3]],
            num_clusters=4,
            strict=True,
        )

    with pytest.raises(ValueError, match="zero-overlap"):
        evaluate_gate1_zero_overlap(
            cluster_sequences=[[0, 4, 1]],
            num_clusters=4,
            strict=True,
        )

    # Valid hard assignments with soft posteriors
    posteriors = [np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]], dtype=np.float64)]
    g1 = evaluate_gate1_zero_overlap(
        cluster_sequences=[[0, 0]],
        num_clusters=3,
        posteriors=posteriors,
        strict=True,
    )
    assert g1["zero_overlap_verified"] is True
    assert g1["mean_posterior_entropy_bits"] > 0.0
    assert g1["mean_top1_top2_margin"] == pytest.approx(0.6, abs=1e-6)
