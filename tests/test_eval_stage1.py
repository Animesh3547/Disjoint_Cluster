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
    evaluate_gate5_disjointness_and_stability,
    evaluate_rhyme_disjointness,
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


def test_gate5_oracle_phoneme_tokens() -> None:
    """Oracle tokens yield 0 WCSR, 0 collision, 1.0 stability & ownership, and high silhouette."""
    phone_seqs, speaker_ids = _make_synthetic_corpus(
        n_speakers=5, utts_per_speaker=10, n_phones=6, frames_per_utt=40, seed=42
    )
    cluster_seqs = [seq.copy() for seq in phone_seqs]
    # Orthogonal continuous embeddings per phoneme (perfect cross-speaker phonetic silhouette = 1.0)
    eye = np.eye(6, dtype=np.float32)
    embs = [eye[seq] for seq in phone_seqs]

    report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=6,
        frame_embeddings=embs,
        seed=42,
    )
    g5 = report["gate5_phonetic_disjointness_and_stability"]
    assert g5["wrong_cell_shift_rate_overall"] == pytest.approx(0.0, abs=1e-6)
    assert g5["wrong_cell_shift_rate_macro"] == pytest.approx(0.0, abs=1e-6)
    assert g5["mean_inter_phoneme_collision"] == pytest.approx(0.0, abs=1e-6)
    assert g5["max_inter_phoneme_collision"] == pytest.approx(0.0, abs=1e-6)
    assert g5["cross_speaker_phonetic_silhouette"] == pytest.approx(1.0, abs=1e-5)
    assert g5["within_speaker_phone_mode_agreement"] == pytest.approx(1.0, abs=1e-6)
    assert g5["across_speaker_phone_mode_agreement"] == pytest.approx(1.0, abs=1e-6)
    assert g5["phone_segment_dedup_edit_similarity"] == pytest.approx(1.0, abs=1e-6)
    assert g5["unique_dominant_phone_ownership_rate"] == pytest.approx(1.0, abs=1e-6)
    assert g5["mean_dominant_cluster_exclusivity"] == pytest.approx(1.0, abs=1e-6)


def test_gate5_speaker_shifted_confused_tokens() -> None:
    """Shifting half of Speaker B's P1 frames into P2 triggers WCSR > 0 and (P1, P2) collision."""
    # 4 speakers, 4 utterances each, clean segments of P1, P2, P3
    phone_seqs: list[list[str]] = []
    cluster_seqs: list[list[int]] = []
    speaker_ids: list[str] = []
    p_map = {"P1": 0, "P2": 1, "P3": 2}

    for spk in ("spk_A", "spk_B", "spk_C", "spk_D"):
        for _ in range(4):
            p_seq = ["P1"] * 8 + ["P2"] * 8 + ["P3"] * 8
            if spk == "spk_B":
                # Half of Speaker B's P1 frames shift into P2's cluster (1)
                c_seq = [0] * 4 + [1] * 4 + [1] * 8 + [2] * 8
            else:
                c_seq = [p_map[p] for p in p_seq]
            phone_seqs.append(p_seq)
            cluster_seqs.append(c_seq)
            speaker_ids.append(spk)

    g5 = evaluate_gate5_disjointness_and_stability(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=3,
        seed=42,
        n_probe_splits=4,
    )
    assert g5["wrong_cell_shift_rate_overall"] > 0.0
    assert g5["max_inter_phoneme_collision"] > 0.0
    pair_sets = [{d["phone_a"], d["phone_b"]} for d in g5["worst_colliding_phone_pairs"]]
    assert {"P1", "P2"} in pair_sets


def test_gate5_flickering_vs_stable_sequences() -> None:
    """Alternating cluster flicker scores strictly lower on dedup edit similarity than stable seqs."""
    phone_seqs = [["P1"] * 10 + ["P2"] * 10 for _ in range(8)]
    speaker_ids = ["spk_A"] * 4 + ["spk_B"] * 4

    stable_clusters = [[0] * 10 + [1] * 10 for _ in range(8)]
    flicker_clusters = [
        ([0, 2, 0, 2, 0, 2, 0, 2, 0, 2] + [1, 3, 1, 3, 1, 3, 1, 3, 1, 3])
        if i % 2 == 0
        else [0] * 10 + [1] * 10
        for i in range(8)
    ]

    g5_stable = evaluate_gate5_disjointness_and_stability(
        cluster_sequences=stable_clusters,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=4,
        seed=42,
        n_probe_splits=2,
    )
    g5_flicker = evaluate_gate5_disjointness_and_stability(
        cluster_sequences=flicker_clusters,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=4,
        seed=42,
        n_probe_splits=2,
    )
    assert g5_stable["phone_segment_dedup_edit_similarity"] == pytest.approx(1.0, abs=1e-6)
    assert g5_flicker["phone_segment_dedup_edit_similarity"] < g5_stable["phone_segment_dedup_edit_similarity"]


def test_gate5_mrt_rhyme_disjointness() -> None:
    """Verify ideal rhyme-disjoint vs speaker-collapsed minimal-pair onset collisions."""
    # 2 rhyme groups ("_at": cat/hat, "_ick": brick/trick) x 2 speakers
    rhyme_groups = ["_at", "_at", "_at", "_at", "_ick", "_ick", "_ick", "_ick"]
    words = ["cat", "hat", "cat", "hat", "brick", "trick", "brick", "trick"]
    speakers = ["S1", "S1", "S2", "S2", "S1", "S1", "S2", "S2"]

    # Ideal: unique cluster per rhyme group (10, 11) and unique cluster per onset phoneme (0,1,2,3)
    ideal_onsets = [[0, 0], [1, 1], [0, 0], [1, 1], [2, 2], [3, 3], [2, 2], [3, 3]]
    ideal_rhymes = [[10, 10, 10], [10, 10, 10], [10, 10, 10], [10, 10, 10], [11, 11, 11], [11, 11, 11], [11, 11, 11], [11, 11, 11]]

    ideal = evaluate_rhyme_disjointness(
        onset_cluster_sequences=ideal_onsets,
        rhyme_cluster_sequences=ideal_rhymes,
        rhyme_group_ids=rhyme_groups,
        word_ids=words,
        speaker_ids=speakers,
        num_clusters=12,
    )
    assert ideal["unique_rhyme_group_ownership_rate"] == pytest.approx(1.0, abs=1e-6)
    assert ideal["shared_rhyme_across_speaker_agreement"] == pytest.approx(1.0, abs=1e-6)
    assert ideal["contrasting_onset_same_speaker_disjointness"] == pytest.approx(1.0, abs=1e-6)
    assert ideal["rhyme_group_ami"] == pytest.approx(1.0, abs=1e-6)
    assert ideal["rhyme_group_ari"] == pytest.approx(1.0, abs=1e-6)

    # Speaker-collapsed onsets: S1 collapses all onsets to cluster 0, S2 collapses all to cluster 1
    collapsed_onsets = [[0, 0], [0, 0], [1, 1], [1, 1], [0, 0], [0, 0], [1, 1], [1, 1]]
    collapsed = evaluate_rhyme_disjointness(
        onset_cluster_sequences=collapsed_onsets,
        rhyme_cluster_sequences=ideal_rhymes,
        rhyme_group_ids=rhyme_groups,
        word_ids=words,
        speaker_ids=speakers,
        num_clusters=12,
    )
    assert collapsed["contrasting_onset_same_speaker_disjointness"] == pytest.approx(0.0, abs=1e-6)
