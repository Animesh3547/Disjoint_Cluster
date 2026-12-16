"""Model-agnostic 4-gate Stage 1 evaluation harness.

Evaluates discrete cluster sequences on unseen test speakers across:
  Gate 1: Strict zero-overlap verification (hard partition C_i ∩ C_j = ∅).
  Gate 2: Unseen-speaker erasure (linear & MLP probes, selectivity, EER, H(S|C)).
  Gate 3: Phonetic grouping & minimal-pair consistency (PNMI, purities, AMI, ARI, ABX).
  Gate 4: Codebook health & exact bitrate (utilization, perplexity, erank, raw/dedup bps).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    accuracy_score,
    f1_score,
    mutual_info_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _is_valid_cluster_id(val: Any, num_clusters: int) -> tuple[bool, bool]:
    """Return (is_multi_cluster, is_invalid_or_null) for a single frame entry."""
    if isinstance(val, (list, tuple, set, dict, np.ndarray)):
        return True, False
    if val is None or isinstance(val, (bool, np.bool_)):
        return False, True
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        return False, not (0 <= iv < num_clusters)
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)) or not float(val).is_integer():
            return False, True
        iv = int(val)
        return False, not (0 <= iv < num_clusters)
    return False, True


def evaluate_gate1_zero_overlap(
    cluster_sequences: Sequence[Sequence[Any] | np.ndarray],
    num_clusters: int,
    posteriors: Sequence[np.ndarray] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify every frame maps to exactly one integer cluster ID in [0, K-1].

    When optional soft frame posteriors p(c | x) are provided, also computes mean
    posterior entropy (bits) and mean top-1 minus top-2 confidence margin.
    """
    if num_clusters <= 0:
        raise ValueError(f"num_clusters must be positive, got {num_clusters}")
    if len(cluster_sequences) == 0:
        raise ValueError("cluster_sequences must not be empty")

    total_frames = 0
    multi_cluster_frames = 0
    invalid_or_null_frames = 0

    for utt_idx, seq in enumerate(cluster_sequences):
        seq_list = seq.tolist() if isinstance(seq, np.ndarray) else list(seq)
        if len(seq_list) == 0:
            raise ValueError(f"Utterance {utt_idx} has 0 frames")
        for val in seq_list:
            total_frames += 1
            is_multi, is_invalid = _is_valid_cluster_id(val, num_clusters)
            if is_multi:
                multi_cluster_frames += 1
            if is_invalid:
                invalid_or_null_frames += 1

    overlap_rate = multi_cluster_frames / total_frames if total_frames > 0 else 0.0
    passed = (total_frames > 0) and (multi_cluster_frames == 0) and (invalid_or_null_frames == 0)

    if strict and not passed:
        raise ValueError(
            "Gate 1 zero-overlap assertion failed: "
            f"multi_cluster_frames={multi_cluster_frames}, "
            f"invalid_or_null_frames={invalid_or_null_frames}, "
            f"total_frames={total_frames}"
        )

    result: dict[str, Any] = {
        "zero_overlap_verified": bool(passed),
        "overlap_rate": float(overlap_rate),
        "multi_cluster_frames": int(multi_cluster_frames),
        "invalid_or_null_frames": int(invalid_or_null_frames),
        "total_frames": int(total_frames),
        "mean_posterior_entropy_bits": None,
        "mean_top1_top2_margin": None,
    }

    if posteriors is not None:
        if len(posteriors) != len(cluster_sequences):
            raise ValueError("posteriors length must match cluster_sequences length")
        entropies: list[np.ndarray] = []
        margins: list[np.ndarray] = []
        for utt_idx, (seq, post) in enumerate(zip(cluster_sequences, posteriors)):
            post_arr = np.asarray(post, dtype=np.float64)
            if post_arr.ndim != 2 or post_arr.shape != (len(seq), num_clusters):
                raise ValueError(
                    f"Utterance {utt_idx} posterior shape {post_arr.shape} does not match "
                    f"({len(seq)}, {num_clusters})"
                )
            p_clip = np.clip(post_arr, 1e-12, 1.0)
            p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
            ent = -np.sum(p_clip * np.log2(p_clip), axis=1)
            entropies.append(ent)
            if num_clusters >= 2:
                sorted_p = np.sort(p_clip, axis=1)
                margins.append(sorted_p[:, -1] - sorted_p[:, -2])
            else:
                margins.append(np.ones(len(seq), dtype=np.float64))

        result["mean_posterior_entropy_bits"] = float(np.mean(np.concatenate(entropies)))
        result["mean_top1_top2_margin"] = float(np.mean(np.concatenate(margins)))

    return result


def _run_cv_probe(
    X: np.ndarray,
    y: np.ndarray,
    model_kind: str,
    n_splits: int,
    seed: int,
) -> tuple[float, float]:
    """Run stratified CV for either a regularized linear or 2-layer MLP probe."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_pred_all = np.empty_like(y)

    for train_idx, test_idx in skf.split(X, y):
        if model_kind == "linear":
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ])
        elif model_kind == "mlp":
            clf = Pipeline([
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-2,
                        max_iter=500,
                        random_state=seed,
                    ),
                ),
            ])
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        clf.fit(X[train_idx], y[train_idx])
        y_pred_all[test_idx] = clf.predict(X[test_idx])

    acc = float(accuracy_score(y, y_pred_all))
    macro_f1 = float(f1_score(y, y_pred_all, average="macro", zero_division=0.0))
    return acc, macro_f1


def _compute_eer(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Equal Error Rate (EER) in [0, 1] from binary labels and scores."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    for i in range(len(diff)):
        if diff[i] == 0.0:
            return float(fpr[i])
        if i + 1 < len(diff) and diff[i] * diff[i + 1] < 0.0:
            t = -diff[i] / (diff[i + 1] - diff[i])
            return float(fpr[i] + t * (fpr[i + 1] - fpr[i]))
    idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def evaluate_gate2_speaker_erasure(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    speaker_ids: Sequence[int | str],
    num_clusters: int,
    seed: int = 42,
    n_probe_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate unseen-speaker erasure via linear/MLP probes, selectivity, EER, and H(S|C)."""
    if len(cluster_sequences) != len(speaker_ids):
        raise ValueError("cluster_sequences and speaker_ids must have the same length")

    unique_speakers, y_spk = np.unique(np.asarray(speaker_ids), return_inverse=True)
    n_speakers = len(unique_speakers)
    if n_speakers < 2:
        raise ValueError(f"Need at least 2 unseen test speakers for Gate 2, got {n_speakers}")

    # Utterance-level normalized cluster histograms
    n_utts = len(cluster_sequences)
    hist_matrix = np.zeros((n_utts, num_clusters), dtype=np.float64)
    for u_idx, seq in enumerate(cluster_sequences):
        arr = np.asarray(seq, dtype=np.int64)
        counts = np.bincount(arr, minlength=num_clusters)
        hist_matrix[u_idx] = counts / len(arr)

    counts_per_spk = np.bincount(y_spk)
    min_utts_per_spk = int(counts_per_spk.min())
    if min_utts_per_spk < 2:
        raise ValueError(
            f"Each test speaker needs >= 2 utterances for stratified probing, got min={min_utts_per_spk}"
        )
    effective_splits = min(n_probe_splits, min_utts_per_spk)

    linear_acc, linear_f1 = _run_cv_probe(hist_matrix, y_spk, "linear", effective_splits, seed)
    mlp_acc, mlp_f1 = _run_cv_probe(hist_matrix, y_spk, "mlp", effective_splits, seed)

    # Selectivity control on randomly permuted speaker labels
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(y_spk)
    lin_ctrl_acc, _ = _run_cv_probe(hist_matrix, y_perm, "linear", effective_splits, seed)
    mlp_ctrl_acc, _ = _run_cv_probe(hist_matrix, y_perm, "mlp", effective_splits, seed)

    # Unseen-speaker verification EER via pairwise cosine similarity
    norms = np.linalg.norm(hist_matrix, axis=1, keepdims=True)
    normed = np.divide(hist_matrix, norms, out=np.zeros_like(hist_matrix), where=norms > 0)
    sim_matrix = normed @ normed.T
    triu_i, triu_j = np.triu_indices(n_utts, k=1)
    pair_scores = sim_matrix[triu_i, triu_j]
    pair_labels = (y_spk[triu_i] == y_spk[triu_j]).astype(np.int64)
    eer = _compute_eer(pair_labels, pair_scores)

    # Frame-level conditional speaker entropy H(S | C) / log2(|S|) and I(S; C)
    clusters_flat = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in cluster_sequences])
    speakers_flat = np.concatenate([
        np.full(len(seq), y_spk[i], dtype=np.int64) for i, seq in enumerate(cluster_sequences)
    ])
    contingency = np.zeros((n_speakers, num_clusters), dtype=np.float64)
    np.add.at(contingency, (speakers_flat, clusters_flat), 1.0)

    total_frames = contingency.sum()
    p_s = contingency.sum(axis=1) / total_frames
    h_s_bits = float(-np.sum(p_s[p_s > 0] * np.log2(p_s[p_s > 0])))

    cluster_totals = contingency.sum(axis=0)
    active_mask = cluster_totals > 0
    h_s_given_c_bits = 0.0
    for c_idx in np.where(active_mask)[0]:
        p_c = cluster_totals[c_idx] / total_frames
        p_s_given_c = contingency[:, c_idx] / cluster_totals[c_idx]
        nz = p_s_given_c > 0
        h_s_given_c_bits += float(p_c * (-np.sum(p_s_given_c[nz] * np.log2(p_s_given_c[nz]))))

    max_h_s_bits = math.log2(n_speakers)
    norm_cond_entropy = h_s_given_c_bits / max_h_s_bits if max_h_s_bits > 0 else 0.0
    mi_s_c_bits = max(0.0, h_s_bits - h_s_given_c_bits)

    active_counts = cluster_totals[active_mask]
    return {
        "n_test_speakers": int(n_speakers),
        "n_test_utterances": int(n_utts),
        "n_probe_cv_splits": int(effective_splits),
        "uniform_chance_floor": float(1.0 / n_speakers),
        "linear_probe_accuracy": float(linear_acc),
        "linear_probe_macro_f1": float(linear_f1),
        "mlp_probe_accuracy": float(mlp_acc),
        "mlp_probe_macro_f1": float(mlp_f1),
        "nonlinear_minus_linear_gap": float(mlp_acc - linear_acc),
        "linear_random_control_accuracy": float(lin_ctrl_acc),
        "mlp_random_control_accuracy": float(mlp_ctrl_acc),
        "linear_selectivity": float(linear_acc - lin_ctrl_acc),
        "mlp_selectivity": float(mlp_acc - mlp_ctrl_acc),
        "verification_eer": float(eer),
        "verification_eer_pct": float(eer * 100.0),
        "conditional_speaker_entropy_bits": float(h_s_given_c_bits),
        "normalized_conditional_speaker_entropy": float(norm_cond_entropy),
        "speaker_cluster_mutual_info_bits": float(mi_s_c_bits),
        "min_active_cluster_frame_count": int(active_counts.min()) if len(active_counts) > 0 else 0,
        "median_active_cluster_frame_count": float(np.median(active_counts))
        if len(active_counts) > 0
        else 0.0,
        "low_count_clusters_lt_30": int(np.sum(active_counts < 30)),
    }


def _dtw_hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized DTW distance between two 1D discrete cluster sequences."""
    la, lb = len(a), len(b)
    if la == 1 and lb == 1:
        return 0.0 if a[0] == b[0] else 1.0
    dp = np.full((la + 1, lb + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, la + 1):
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0.0 if ai == b[j - 1] else 1.0
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[la, lb] / (la + lb))


def _extract_contiguous_segments(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    phone_sequences: Sequence[Sequence[int | str] | np.ndarray],
    speaker_ids: Sequence[int | str],
) -> list[tuple[np.ndarray, Any, Any]]:
    """Extract contiguous same-phone segments as (cluster_subseq, phone_label, speaker_id)."""
    segments: list[tuple[np.ndarray, Any, Any]] = []
    for c_seq, p_seq, spk in zip(cluster_sequences, phone_sequences, speaker_ids):
        c_arr = np.asarray(c_seq, dtype=np.int64)
        p_list = p_seq.tolist() if isinstance(p_seq, np.ndarray) else list(p_seq)
        start = 0
        for idx in range(1, len(p_list) + 1):
            if idx == len(p_list) or p_list[idx] != p_list[start]:
                segments.append((c_arr[start:idx], p_list[start], spk))
                start = idx
    return segments


def _evaluate_abx(
    segments: list[tuple[np.ndarray, Any, Any]],
    max_triplets: int,
    seed: int,
) -> tuple[float | None, float | None, int, int]:
    """Compute within-speaker and across-speaker ABX error rates."""
    by_spk_label: dict[Any, dict[Any, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    by_label_spk: dict[Any, dict[Any, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for seg_clusters, label, spk in segments:
        by_spk_label[spk][label].append(seg_clusters)
        by_label_spk[label][spk].append(seg_clusters)

    rng = np.random.default_rng(seed)

    # Within-speaker candidates: speaker has >=2 labels, and at least one label has >=2 segments
    within_spks = [
        spk
        for spk, lbl_map in by_spk_label.items()
        if len(lbl_map) >= 2 and any(len(segs) >= 2 for segs in lbl_map.values())
    ]
    within_err = 0.0
    within_count = 0
    if within_spks:
        for _ in range(max_triplets):
            spk = within_spks[int(rng.integers(len(within_spks)))]
            lbl_map = by_spk_label[spk]
            multi_lbls = [lbl for lbl, segs in lbl_map.items() if len(segs) >= 2]
            lbl_a = multi_lbls[int(rng.integers(len(multi_lbls)))]
            other_lbls = [lbl for lbl in lbl_map.keys() if lbl != lbl_a]
            lbl_b = other_lbls[int(rng.integers(len(other_lbls)))]

            segs_a = lbl_map[lbl_a]
            i_a, i_x = rng.choice(len(segs_a), size=2, replace=False)
            seg_a, seg_x = segs_a[int(i_a)], segs_a[int(i_x)]
            segs_b = lbl_map[lbl_b]
            seg_b = segs_b[int(rng.integers(len(segs_b)))]

            d_ax = _dtw_hamming_distance(seg_a, seg_x)
            d_bx = _dtw_hamming_distance(seg_b, seg_x)
            if d_ax > d_bx:
                within_err += 1.0
            elif d_ax == d_bx:
                within_err += 0.5
            within_count += 1

    # Across-speaker candidates: s1 has (lbl_a, lbl_b), s2 != s1 has lbl_a
    across_configs: list[tuple[Any, Any, Any, Any]] = []
    for spk1, lbl_map in by_spk_label.items():
        if len(lbl_map) < 2:
            continue
        for lbl_a in lbl_map:
            other_spks = [s2 for s2 in by_label_spk[lbl_a] if s2 != spk1]
            if not other_spks:
                continue
            other_lbls = [lbl for lbl in lbl_map if lbl != lbl_a]
            for lbl_b in other_lbls:
                for spk2 in other_spks:
                    across_configs.append((spk1, spk2, lbl_a, lbl_b))

    across_err = 0.0
    across_count = 0
    if across_configs:
        for _ in range(max_triplets):
            spk1, spk2, lbl_a, lbl_b = across_configs[int(rng.integers(len(across_configs)))]
            segs_a1 = by_spk_label[spk1][lbl_a]
            segs_b1 = by_spk_label[spk1][lbl_b]
            segs_a2 = by_spk_label[spk2][lbl_a]
            seg_a = segs_a1[int(rng.integers(len(segs_a1)))]
            seg_b = segs_b1[int(rng.integers(len(segs_b1)))]
            seg_x = segs_a2[int(rng.integers(len(segs_a2)))]

            d_ax = _dtw_hamming_distance(seg_a, seg_x)
            d_bx = _dtw_hamming_distance(seg_b, seg_x)
            if d_ax > d_bx:
                across_err += 1.0
            elif d_ax == d_bx:
                across_err += 0.5
            across_count += 1

    w_rate = within_err / within_count if within_count > 0 else None
    a_rate = across_err / across_count if across_count > 0 else None
    return w_rate, a_rate, within_count, across_count


def evaluate_gate3_phonetic_grouping(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    phone_sequences: Sequence[Sequence[int | str] | np.ndarray],
    speaker_ids: Sequence[int | str],
    abx_segments: Sequence[tuple[Sequence[int] | np.ndarray, Any, Any]] | None = None,
    max_abx_triplets: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute PNMI, Phone/Cluster Purity, AMI, ARI, and Within/Across-Speaker ABX."""
    if len(cluster_sequences) != len(phone_sequences) or len(cluster_sequences) != len(speaker_ids):
        raise ValueError("cluster_sequences, phone_sequences, and speaker_ids must align in length")

    for idx, (c_seq, p_seq) in enumerate(zip(cluster_sequences, phone_sequences)):
        if len(c_seq) != len(p_seq):
            raise ValueError(
                f"Utterance {idx} frame length mismatch: clusters={len(c_seq)}, phones={len(p_seq)}"
            )

    clusters_flat = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in cluster_sequences])
    phones_raw = [p for seq in phone_sequences for p in (seq.tolist() if isinstance(seq, np.ndarray) else seq)]
    _, phones_flat = np.unique(np.asarray(phones_raw), return_inverse=True)

    _, c_inv = np.unique(clusters_flat, return_inverse=True)
    n_phones = int(phones_flat.max()) + 1
    n_used_clusters = int(c_inv.max()) + 1

    contingency = np.zeros((n_phones, n_used_clusters), dtype=np.float64)
    np.add.at(contingency, (phones_flat, c_inv), 1.0)
    total = contingency.sum()

    p_p = contingency.sum(axis=1) / total
    h_p = float(-np.sum(p_p[p_p > 0] * np.log(p_p[p_p > 0])))
    mi_nats = float(mutual_info_score(None, None, contingency=contingency))
    pnmi = mi_nats / h_p if h_p > 0 else 0.0

    phone_purity = float(contingency.max(axis=1).sum() / total)
    cluster_purity = float(contingency.max(axis=0).sum() / total)
    ami = float(adjusted_mutual_info_score(phones_flat, c_inv))
    ari = float(adjusted_rand_score(phones_flat, c_inv))

    if abx_segments is not None:
        seg_list = [(np.asarray(c, dtype=np.int64), lbl, spk) for c, lbl, spk in abx_segments]
    else:
        seg_list = _extract_contiguous_segments(cluster_sequences, phone_sequences, speaker_ids)

    within_abx, across_abx, n_within, n_across = _evaluate_abx(seg_list, max_abx_triplets, seed)
    drift_gap = (
        float(across_abx - within_abx)
        if (within_abx is not None and across_abx is not None)
        else None
    )

    return {
        "pnmi": float(pnmi),
        "phone_purity": float(phone_purity),
        "cluster_purity": float(cluster_purity),
        "ami": float(ami),
        "ari": float(ari),
        "within_speaker_abx_error": within_abx,
        "across_speaker_abx_error": across_abx,
        "abx_speaker_drift_gap": drift_gap,
        "abx_within_triplets": int(n_within),
        "abx_across_triplets": int(n_across),
    }


def evaluate_gate4_codebook_health(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    num_clusters: int,
    codebook_centroids: np.ndarray | None = None,
    frame_rate_hz: float = 50.0,
) -> dict[str, Any]:
    """Compute codebook utilization, normalized perplexity, effective rank, and bitrates."""
    if num_clusters <= 0:
        raise ValueError(f"num_clusters must be positive, got {num_clusters}")
    if frame_rate_hz <= 0:
        raise ValueError(f"frame_rate_hz must be positive, got {frame_rate_hz}")

    clusters_flat = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in cluster_sequences])
    total_frames = len(clusters_flat)
    counts = np.bincount(clusters_flat, minlength=num_clusters)

    active_clusters = int(np.sum(counts > 0))
    active_utilization = active_clusters / num_clusters

    probs = counts[counts > 0] / total_frames
    entropy_nats = float(-np.sum(probs * np.log(probs)))
    perplexity = math.exp(entropy_nats)
    normalized_perplexity = perplexity / num_clusters

    # Run-length deduplicated token count across utterances
    total_dedup_tokens = 0
    for seq in cluster_sequences:
        arr = np.asarray(seq, dtype=np.int64)
        if len(arr) > 0:
            total_dedup_tokens += 1 + int(np.sum(arr[1:] != arr[:-1]))

    bits_per_token = math.log2(num_clusters) if num_clusters > 1 else 0.0
    raw_bitrate_bps = frame_rate_hz * bits_per_token
    duration_sec = total_frames / frame_rate_hz
    dedup_tokens_per_sec = total_dedup_tokens / duration_sec
    dedup_bitrate_bps = dedup_tokens_per_sec * bits_per_token

    erank: float | None = None
    erank_ratio: float | None = None
    if codebook_centroids is not None:
        mat = np.asarray(codebook_centroids, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != num_clusters:
            raise ValueError(
                f"codebook_centroids shape {mat.shape} incompatible with num_clusters={num_clusters}"
            )
        sv = np.linalg.svd(mat, compute_uv=False)
        sv_sum = float(sv.sum())
        if sv_sum > 0.0:
            sv_norm = sv[sv > 0] / sv_sum
            erank = float(math.exp(-np.sum(sv_norm * np.log(sv_norm))))
            erank_ratio = erank / min(mat.shape[0], mat.shape[1])
        else:
            erank = 0.0
            erank_ratio = 0.0

    return {
        "num_clusters": int(num_clusters),
        "active_clusters": active_clusters,
        "active_utilization": float(active_utilization),
        "active_utilization_pct": float(active_utilization * 100.0),
        "perplexity": float(perplexity),
        "normalized_perplexity": float(normalized_perplexity),
        "effective_rank": erank,
        "effective_rank_ratio": erank_ratio,
        "frame_rate_hz": float(frame_rate_hz),
        "raw_bitrate_bps": float(raw_bitrate_bps),
        "deduplicated_bitrate_bps": float(dedup_bitrate_bps),
        "dedup_tokens_per_sec": float(dedup_tokens_per_sec),
        "total_dedup_tokens": int(total_dedup_tokens),
        "total_frames": int(total_frames),
    }


def _levenshtein_distance(a: Sequence[int], b: Sequence[int]) -> int:
    """Exact Levenshtein edit distance between two integer token sequences."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _dedup_seq(arr: np.ndarray) -> tuple[int, ...]:
    """Run-length collapse consecutive identical integer cluster IDs."""
    if len(arr) == 0:
        return ()
    keep = np.empty(len(arr), dtype=bool)
    keep[0] = True
    keep[1:] = arr[1:] != arr[:-1]
    return tuple(int(x) for x in arr[keep])


def _compute_cross_speaker_silhouette(
    frame_embeddings: Sequence[np.ndarray],
    phone_sequences: Sequence[Sequence[Any] | np.ndarray],
    speaker_ids: Sequence[Any],
    silence_label: int | str | None,
    max_samples: int = 4000,
    seed: int = 42,
) -> float | None:
    """Compute cosine silhouette using strictly across-speaker frame pairs."""
    if len(frame_embeddings) != len(phone_sequences):
        raise ValueError("frame_embeddings length must match phone_sequences length")

    emb_list: list[np.ndarray] = []
    ph_list: list[Any] = []
    spk_list: list[Any] = []
    for emb, p_seq, spk in zip(frame_embeddings, phone_sequences, speaker_ids):
        p_arr = np.asarray(p_seq)
        emb_arr = np.asarray(emb, dtype=np.float32)
        if len(emb_arr) != len(p_arr):
            raise ValueError(f"Embedding length {len(emb_arr)} != phone length {len(p_arr)}")
        mask = np.ones(len(p_arr), dtype=bool) if silence_label is None else (p_arr != silence_label)
        if np.any(mask):
            emb_list.append(emb_arr[mask])
            ph_list.extend(p_arr[mask].tolist())
            spk_list.extend([spk] * int(mask.sum()))

    if not emb_list:
        return None

    E_all = np.concatenate(emb_list, axis=0)
    _, ph_int_all = np.unique(np.asarray(ph_list), return_inverse=True)
    _, spk_int_all = np.unique(np.asarray(spk_list), return_inverse=True)
    if len(np.unique(ph_int_all)) < 2 or len(np.unique(spk_int_all)) < 2:
        return None

    # Balanced deterministic subsample across base phonemes
    rng = np.random.default_rng(seed)
    n_phones = int(ph_int_all.max()) + 1
    per_phone = max(1, max_samples // n_phones)
    chosen_indices: list[np.ndarray] = []
    for p_id in range(n_phones):
        idxs = np.where(ph_int_all == p_id)[0]
        if len(idxs) > per_phone:
            chosen_indices.append(rng.choice(idxs, size=per_phone, replace=False))
        elif len(idxs) > 0:
            chosen_indices.append(idxs)
    sel = np.sort(np.concatenate(chosen_indices))
    if len(sel) > max_samples:
        sel = np.sort(rng.choice(sel, size=max_samples, replace=False))

    E = E_all[sel].astype(np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E = np.divide(E, np.maximum(norms, 1e-8))
    ph = ph_int_all[sel]
    spk = spk_int_all[sel]

    dist = 1.0 - (E @ E.T)
    np.clip(dist, 0.0, 2.0, out=dist)

    sil_vals: list[float] = []
    uniq_ph = np.unique(ph)
    for i in range(len(sel)):
        pi = ph[i]
        si = spk[i]
        other_spk = spk != si
        same_ph_mask = (ph == pi) & other_spk
        if not np.any(same_ph_mask):
            continue
        a_i = float(dist[i, same_ph_mask].mean())
        b_i = math.inf
        for q in uniq_ph:
            if q == pi:
                continue
            other_ph_mask = (ph == q) & other_spk
            if np.any(other_ph_mask):
                val = float(dist[i, other_ph_mask].mean())
                if val < b_i:
                    b_i = val
        if math.isfinite(b_i):
            denom = max(a_i, b_i)
            sil_vals.append((b_i - a_i) / denom if denom > 0.0 else 0.0)

    return float(np.mean(sil_vals)) if sil_vals else None


def evaluate_gate5_disjointness_and_stability(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    phone_sequences: Sequence[Sequence[int | str] | np.ndarray],
    speaker_ids: Sequence[int | str],
    num_clusters: int,
    frame_embeddings: Sequence[np.ndarray] | None = None,
    word_segments: Sequence[tuple[Sequence[int] | np.ndarray, str, Any]] | None = None,
    silence_label: int | str | None = "SIL",
    phone_vocab: Sequence[str] | None = None,
    seed: int = 42,
    n_probe_splits: int = 5,
    max_stability_pairs: int = 2000,
) -> dict[str, Any]:
    """Compute Gate 5: High-D phonetic disjointness, repetition stability & unit ownership."""
    if len(cluster_sequences) != len(phone_sequences) or len(cluster_sequences) != len(speaker_ids):
        raise ValueError("cluster_sequences, phone_sequences, and speaker_ids must align in length")

    # Build filtered per-utterance non-silence speech sequences
    speech_c_utts: list[np.ndarray] = []
    speech_p_raw_utts: list[list[Any]] = []
    all_raw_phones: list[Any] = []

    for c_seq, p_seq in zip(cluster_sequences, phone_sequences):
        c_arr = np.asarray(c_seq, dtype=np.int64)
        p_arr = np.asarray(p_seq)
        if len(c_arr) != len(p_arr):
            raise ValueError(f"Frame length mismatch: clusters={len(c_arr)}, phones={len(p_arr)}")
        mask = np.ones(len(p_arr), dtype=bool) if silence_label is None else (p_arr != silence_label)
        c_sub = c_arr[mask]
        p_sub = p_arr[mask].tolist()
        speech_c_utts.append(c_sub)
        speech_p_raw_utts.append(p_sub)
        all_raw_phones.extend(p_sub)

    if not all_raw_phones:
        raise ValueError("No non-silence speech frames found for Gate 5 evaluation")

    uniq_raw_phones, all_p_int = np.unique(np.asarray(all_raw_phones), return_inverse=True)
    phone_to_idx = {val.item() if hasattr(val, "item") else val: idx for idx, val in enumerate(uniq_raw_phones)}
    n_phones = len(uniq_raw_phones)

    def _phone_name(p_raw: Any) -> str:
        if phone_vocab is not None and isinstance(p_raw, (int, np.integer)):
            return str(phone_vocab[int(p_raw)])
        return str(p_raw)

    phone_names = [_phone_name(v.item() if hasattr(v, "item") else v) for v in uniq_raw_phones]

    speech_p_utts = [
        np.array([phone_to_idx[x] for x in p_sub], dtype=np.int64) for p_sub in speech_p_raw_utts
    ]
    n_speech_frames = int(len(all_p_int))

    # --- Rule 1A: Out-of-sample Wrong-Cell Shift Rate via Stratified Utterance CV ---
    _, y_spk = np.unique(np.asarray(speaker_ids), return_inverse=True)
    min_utts = int(np.bincount(y_spk).min())
    effective_splits = min(n_probe_splits, min_utts)
    if effective_splits < 2:
        raise ValueError(f"Need >= 2 utterances per speaker for Gate 5 CV, got min={min_utts}")

    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    wrong_flags_all: list[np.ndarray] = []
    true_phones_cv_all: list[np.ndarray] = []
    dummy_X = np.zeros((len(cluster_sequences), 1), dtype=np.float32)

    for train_idx, test_idx in skf.split(dummy_X, y_spk):
        train_cont = np.zeros((n_phones, num_clusters), dtype=np.int64)
        for u_i in train_idx:
            if len(speech_c_utts[u_i]) > 0:
                np.add.at(train_cont, (speech_p_utts[u_i], speech_c_utts[u_i]), 1)

        cluster_sums = train_cont.sum(axis=0)
        cluster_to_phone = np.full(num_clusters, -1, dtype=np.int64)
        seen_c = cluster_sums > 0
        cluster_to_phone[seen_c] = np.argmax(train_cont[:, seen_c], axis=0)

        for u_i in test_idx:
            c_u = speech_c_utts[u_i]
            p_u = speech_p_utts[u_i]
            if len(c_u) > 0:
                pred_p = cluster_to_phone[c_u]
                wrong_flags_all.append(pred_p != p_u)
                true_phones_cv_all.append(p_u)

    wrong_flat = np.concatenate(wrong_flags_all)
    true_p_cv = np.concatenate(true_phones_cv_all)
    wcsr_overall = float(np.mean(wrong_flat))
    wcsr_per_phone = [
        float(np.mean(wrong_flat[true_p_cv == p_id]))
        for p_id in range(n_phones)
        if np.any(true_p_cv == p_id)
    ]
    wcsr_macro = float(np.mean(wcsr_per_phone))

    # --- Rule 1B & Rule 3: Full Contingency Matrix (Non-Silence Speech Frames) ---
    all_c_flat = np.concatenate([c for c in speech_c_utts if len(c) > 0])
    cont = np.zeros((n_phones, num_clusters), dtype=np.float64)
    np.add.at(cont, (all_p_int, all_c_flat), 1.0)

    p_c_given_p = cont / np.maximum(cont.sum(axis=1, keepdims=True), 1.0)
    pair_overlaps: list[tuple[float, int, int]] = []
    for a in range(n_phones):
        if a + 1 >= n_phones:
            break
        ov_row = np.minimum(p_c_given_p[a : a + 1], p_c_given_p[a + 1 :]).sum(axis=1)
        for offset_b, val in enumerate(ov_row):
            pair_overlaps.append((float(val), a, a + 1 + offset_b))

    if pair_overlaps:
        ov_vals = [x[0] for x in pair_overlaps]
        mean_collision = float(np.mean(ov_vals))
        max_collision = float(np.max(ov_vals))
        top_pairs = sorted(pair_overlaps, key=lambda x: -x[0])[:3]
        worst_pairs = [
            {"phone_a": phone_names[a], "phone_b": phone_names[b], "overlap": round(val, 4)}
            for val, a, b in top_pairs
        ]
    else:
        mean_collision = 0.0
        max_collision = 0.0
        worst_pairs = []

    # Rule 3: Unique Dominant Phone Ownership & Exclusivity
    dom_cluster = np.argmax(p_c_given_p, axis=1)
    owner_counts = np.bincount(dom_cluster, minlength=num_clusters)
    unique_ownership_rate = float(np.mean(owner_counts[dom_cluster] == 1))
    col_sums = np.maximum(cont.sum(axis=0), 1.0)
    p_p_given_c = cont / col_sums[None, :]
    mean_exclusivity = float(np.mean([p_p_given_c[p_i, dom_cluster[p_i]] for p_i in range(n_phones)]))

    # Rule 1C: Cross-Speaker Phonetic Silhouette (when embeddings provided)
    cross_spk_sil = (
        _compute_cross_speaker_silhouette(
            frame_embeddings=frame_embeddings,
            phone_sequences=phone_sequences,
            speaker_ids=speaker_ids,
            silence_label=silence_label,
            max_samples=4000,
            seed=seed,
        )
        if frame_embeddings is not None
        else None
    )

    # --- Rule 2: Phoneme-Segment Repetition Stability ---
    seg_list: list[tuple[int, int, Any, tuple[int, ...]]] = []
    for c_arr, p_arr, spk in zip(speech_c_utts, speech_p_utts, speaker_ids):
        if len(c_arr) == 0:
            continue
        start = 0
        for idx in range(1, len(p_arr) + 1):
            if idx == len(p_arr) or p_arr[idx] != p_arr[start]:
                sub_c = c_arr[start:idx]
                modal_c = int(np.bincount(sub_c).argmax())
                seg_list.append((int(p_arr[start]), modal_c, spk, _dedup_seq(sub_c)))
                start = idx

    by_spk_ph: dict[tuple[Any, int], list[int]] = defaultdict(list)
    by_ph_modes: dict[int, list[int]] = defaultdict(list)
    by_ph_segs: dict[int, dict[Any, list[tuple[int, ...]]]] = defaultdict(lambda: defaultdict(list))

    for ph_i, modal_c, spk, dedup_c in seg_list:
        by_spk_ph[(spk, ph_i)].append(modal_c)
        by_ph_modes[ph_i].append(modal_c)
        by_ph_segs[ph_i][spk].append(dedup_c)

    within_agrees = [
        float(np.bincount(modes).max() / len(modes))
        for modes in by_spk_ph.values()
        if len(modes) >= 2
    ]
    across_agrees = [
        float(np.bincount(modes).max() / len(modes))
        for modes in by_ph_modes.values()
        if len(modes) >= 2
    ]
    within_mode_agree = float(np.mean(within_agrees)) if within_agrees else None
    across_mode_agree = float(np.mean(across_agrees)) if across_agrees else None

    # Cross-speaker phoneme segment dedup edit similarity
    rng = np.random.default_rng(seed)
    cross_ph_candidates = [
        (ph_i, list(spk_map.keys()))
        for ph_i, spk_map in by_ph_segs.items()
        if len(spk_map) >= 2
    ]
    ph_edit_sims: list[float] = []
    if cross_ph_candidates:
        for _ in range(max_stability_pairs):
            ph_i, spks = cross_ph_candidates[int(rng.integers(len(cross_ph_candidates)))]
            s1, s2 = rng.choice(len(spks), size=2, replace=False)
            seq1_list = by_ph_segs[ph_i][spks[int(s1)]]
            seq2_list = by_ph_segs[ph_i][spks[int(s2)]]
            seq1 = seq1_list[int(rng.integers(len(seq1_list)))]
            seq2 = seq2_list[int(rng.integers(len(seq2_list)))]
            denom = max(len(seq1), len(seq2))
            if denom > 0:
                ph_edit_sims.append(1.0 - (_levenshtein_distance(seq1, seq2) / denom))
    phone_dedup_edit_sim = float(np.mean(ph_edit_sims)) if ph_edit_sims else None

    # Repeated-Word Stability across speakers (when word_segments provided)
    word_dedup_edit_sim: float | None = None
    n_eval_words = 0
    if word_segments is not None:
        by_word_spk: dict[str, dict[Any, list[tuple[int, ...]]]] = defaultdict(lambda: defaultdict(list))
        for c_sub, word_str, spk in word_segments:
            w_clean = str(word_str).strip().lower()
            if not w_clean or w_clean in {"<unk>", "spn", "sil"}:
                continue
            d_seq = _dedup_seq(np.asarray(c_sub, dtype=np.int64))
            if d_seq:
                by_word_spk[w_clean][spk].append(d_seq)

        rep_words = [(w, list(smap.keys())) for w, smap in by_word_spk.items() if len(smap) >= 2]
        n_eval_words = len(rep_words)
        if rep_words:
            w_sims: list[float] = []
            for _ in range(max_stability_pairs):
                w, spks = rep_words[int(rng.integers(len(rep_words)))]
                s1, s2 = rng.choice(len(spks), size=2, replace=False)
                l1 = by_word_spk[w][spks[int(s1)]]
                l2 = by_word_spk[w][spks[int(s2)]]
                seq1 = l1[int(rng.integers(len(l1)))]
                seq2 = l2[int(rng.integers(len(l2)))]
                denom = max(len(seq1), len(seq2))
                if denom > 0:
                    w_sims.append(1.0 - (_levenshtein_distance(seq1, seq2) / denom))
            word_dedup_edit_sim = float(np.mean(w_sims)) if w_sims else None

    return {
        "n_speech_frames": n_speech_frames,
        "n_speech_segments": int(len(seg_list)),
        "n_base_phones_evaluated": int(n_phones),
        "wrong_cell_shift_rate_overall": wcsr_overall,
        "wrong_cell_shift_rate_macro": wcsr_macro,
        "mean_inter_phoneme_collision": mean_collision,
        "max_inter_phoneme_collision": max_collision,
        "worst_colliding_phone_pairs": worst_pairs,
        "cross_speaker_phonetic_silhouette": cross_spk_sil,
        "within_speaker_phone_mode_agreement": within_mode_agree,
        "across_speaker_phone_mode_agreement": across_mode_agree,
        "phone_segment_dedup_edit_similarity": phone_dedup_edit_sim,
        "across_speaker_word_dedup_edit_similarity": word_dedup_edit_sim,
        "n_evaluated_repeated_words": int(n_eval_words),
        "unique_dominant_phone_ownership_rate": unique_ownership_rate,
        "mean_dominant_cluster_exclusivity": mean_exclusivity,
    }


def evaluate_rhyme_disjointness(
    onset_cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    rhyme_cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    rhyme_group_ids: Sequence[int | str],
    word_ids: Sequence[int | str],
    speaker_ids: Sequence[int | str],
    num_clusters: int,
) -> dict[str, Any]:
    """Evaluate MRT minimal-pair & rhyme-group disjointness (Rule 3)."""
    n_utts = len(rhyme_cluster_sequences)
    if not (
        len(onset_cluster_sequences) == n_utts
        and len(rhyme_group_ids) == n_utts
        and len(word_ids) == n_utts
        and len(speaker_ids) == n_utts
    ):
        raise ValueError("All MRT inputs must share the same utterance count")
    if n_utts == 0:
        raise ValueError("MRT evaluation inputs must not be empty")

    _, g_int = np.unique(np.asarray(rhyme_group_ids), return_inverse=True)
    n_groups = int(g_int.max()) + 1

    # Frame-level rhyme contingency & AMI/ARI
    rhyme_c_flat = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in rhyme_cluster_sequences])
    rhyme_g_flat = np.concatenate([
        np.full(len(seq), g_int[i], dtype=np.int64) for i, seq in enumerate(rhyme_cluster_sequences)
    ])
    cont = np.zeros((n_groups, num_clusters), dtype=np.float64)
    np.add.at(cont, (rhyme_g_flat, rhyme_c_flat), 1.0)
    p_c_given_g = cont / np.maximum(cont.sum(axis=1, keepdims=True), 1.0)
    dom_cluster = np.argmax(p_c_given_g, axis=1)
    owner_counts = np.bincount(dom_cluster, minlength=num_clusters)
    unique_rhyme_ownership = float(np.mean(owner_counts[dom_cluster] == 1))

    # Utterance-level modal onset and rhyme cluster IDs
    onset_modes = [int(np.bincount(np.asarray(s, dtype=np.int64)).argmax()) for s in onset_cluster_sequences]
    rhyme_modes = [int(np.bincount(np.asarray(s, dtype=np.int64)).argmax()) for s in rhyme_cluster_sequences]

    # Shared rhyme consistency across different words & speakers within each rhyme group
    by_group: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_utts):
        by_group[int(g_int[idx])].append(idx)

    rhyme_pair_matches: list[float] = []
    onset_disjoint_flags: list[float] = []
    for g_idx, utt_indices in by_group.items():
        for a_pos in range(len(utt_indices)):
            u1 = utt_indices[a_pos]
            for b_pos in range(a_pos + 1, len(utt_indices)):
                u2 = utt_indices[b_pos]
                if word_ids[u1] != word_ids[u2] and speaker_ids[u1] != speaker_ids[u2]:
                    rhyme_pair_matches.append(1.0 if rhyme_modes[u1] == rhyme_modes[u2] else 0.0)
                if word_ids[u1] != word_ids[u2] and speaker_ids[u1] == speaker_ids[u2]:
                    onset_disjoint_flags.append(1.0 if onset_modes[u1] != onset_modes[u2] else 0.0)

    if not rhyme_pair_matches:
        # Fallback if no cross-word cross-speaker pair exists: modal fraction per rhyme group
        rhyme_pair_matches = [
            float(np.bincount([rhyme_modes[u] for u in ulist]).max() / len(ulist))
            for ulist in by_group.values()
        ]

    shared_rhyme_agree = float(np.mean(rhyme_pair_matches)) if rhyme_pair_matches else None
    onset_disjointness = float(np.mean(onset_disjoint_flags)) if onset_disjoint_flags else None

    return {
        "n_rhyme_groups": int(n_groups),
        "n_utterances": int(n_utts),
        "unique_rhyme_group_ownership_rate": unique_rhyme_ownership,
        "shared_rhyme_across_speaker_agreement": shared_rhyme_agree,
        "contrasting_onset_same_speaker_disjointness": onset_disjointness,
        "rhyme_group_ami": float(adjusted_mutual_info_score(rhyme_g_flat, rhyme_c_flat)),
        "rhyme_group_ari": float(adjusted_rand_score(rhyme_g_flat, rhyme_c_flat)),
    }


def evaluate_stage1(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    phone_sequences: Sequence[Sequence[int | str] | np.ndarray],
    speaker_ids: Sequence[int | str],
    num_clusters: int,
    codebook_centroids: np.ndarray | None = None,
    posteriors: Sequence[np.ndarray] | None = None,
    abx_segments: Sequence[tuple[Sequence[int] | np.ndarray, Any, Any]] | None = None,
    frame_embeddings: Sequence[np.ndarray] | None = None,
    word_segments: Sequence[tuple[Sequence[int] | np.ndarray, str, Any]] | None = None,
    silence_label: int | str | None = "SIL",
    phone_vocab: Sequence[str] | None = None,
    frame_rate_hz: float = 50.0,
    seed: int = 42,
    n_probe_splits: int = 5,
    max_abx_triplets: int = 1000,
) -> dict[str, Any]:
    """Run all Stage 1 evaluation gates (1-5) and return a JSON-serializable report."""
    gate1 = evaluate_gate1_zero_overlap(
        cluster_sequences=cluster_sequences,
        num_clusters=num_clusters,
        posteriors=posteriors,
        strict=True,
    )
    gate2 = evaluate_gate2_speaker_erasure(
        cluster_sequences=cluster_sequences,
        speaker_ids=speaker_ids,
        num_clusters=num_clusters,
        seed=seed,
        n_probe_splits=n_probe_splits,
    )
    gate3 = evaluate_gate3_phonetic_grouping(
        cluster_sequences=cluster_sequences,
        phone_sequences=phone_sequences,
        speaker_ids=speaker_ids,
        abx_segments=abx_segments,
        max_abx_triplets=max_abx_triplets,
        seed=seed,
    )
    gate4 = evaluate_gate4_codebook_health(
        cluster_sequences=cluster_sequences,
        num_clusters=num_clusters,
        codebook_centroids=codebook_centroids,
        frame_rate_hz=frame_rate_hz,
    )
    gate5 = evaluate_gate5_disjointness_and_stability(
        cluster_sequences=cluster_sequences,
        phone_sequences=phone_sequences,
        speaker_ids=speaker_ids,
        num_clusters=num_clusters,
        frame_embeddings=frame_embeddings,
        word_segments=word_segments,
        silence_label=silence_label,
        phone_vocab=phone_vocab,
        seed=seed,
        n_probe_splits=n_probe_splits,
    )
    return {
        "metadata": {
            "seed": int(seed),
            "num_clusters": int(num_clusters),
            "frame_rate_hz": float(frame_rate_hz),
            "n_utterances": int(len(cluster_sequences)),
        },
        "gate1_zero_overlap": gate1,
        "gate2_speaker_erasure": gate2,
        "gate3_phonetic_grouping": gate3,
        "gate4_codebook_health": gate4,
        "gate5_phonetic_disjointness_and_stability": gate5,
    }
