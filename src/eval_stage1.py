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


def evaluate_stage1(
    cluster_sequences: Sequence[Sequence[int] | np.ndarray],
    phone_sequences: Sequence[Sequence[int | str] | np.ndarray],
    speaker_ids: Sequence[int | str],
    num_clusters: int,
    codebook_centroids: np.ndarray | None = None,
    posteriors: Sequence[np.ndarray] | None = None,
    abx_segments: Sequence[tuple[Sequence[int] | np.ndarray, Any, Any]] | None = None,
    frame_rate_hz: float = 50.0,
    seed: int = 42,
    n_probe_splits: int = 5,
    max_abx_triplets: int = 1000,
) -> dict[str, Any]:
    """Run all four Stage 1 evaluation gates and return a JSON-serializable report."""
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
    }
