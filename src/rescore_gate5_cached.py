"""Fast Gate 5 re-scoring across all cached Phase 1 and Phase 2A View B models.

Computes Gate 5 (High-D Phonetic Disjointness, Repetition Stability & Ownership)
on View B unseen_test (24 speakers, 1,584 utterances) strictly from cached
discrete codes, continuous embeddings, and Phase 0 word/phoneme alignments.
Also appends the Gate 5 comparison table to Docs/WORKSTATION_PROOF_PACKET.md.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from eval_stage1 import evaluate_gate5_disjointness_and_stability

ROOT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"
PARQUET_PATH = ROOT_DIR / "data" / "raw" / "librispeech" / "data" / "dev_clean-00000-of-00001.parquet"

CACHE_P1 = ROOT_DIR / "outputs" / "phase1" / "cache"
CACHE_P2 = ROOT_DIR / "outputs" / "phase2" / "cache"
OUT_JSON_PATH = ROOT_DIR / "outputs" / "phase2" / "gate5_full_scoreboard.json"
PACKET_PATH = ROOT_DIR / "Docs" / "WORKSTATION_PROOF_PACKET.md"

SEED = 42


def _load_word_intervals(unseen_utts: set[str]) -> dict[str, list[dict[str, Any]]]:
    table = pq.read_table(PARQUET_PATH, columns=["id", "words"])
    words_by_utt: dict[str, list[dict[str, Any]]] = {}
    for batch in table.to_batches(max_chunksize=512):
        for row in batch.to_pylist():
            uid = str(row["id"])
            if uid in unseen_utts:
                words_by_utt[uid] = row.get("words") or []
    return words_by_utt


def _extract_word_segments(
    cluster_seqs: list[np.ndarray],
    utterance_ids: list[str],
    speaker_ids: list[str],
    words_by_utt: dict[str, list[dict[str, Any]]],
    frame_rate_hz: float,
) -> list[tuple[np.ndarray, str, str]]:
    """Slice discrete cluster IDs into aligned word intervals."""
    step = 1.0 / frame_rate_hz
    half = 0.0125 if abs(frame_rate_hz - 50.0) < 1e-6 else 0.5 * step
    segments: list[tuple[np.ndarray, str, str]] = []
    for c_seq, uid, spk in zip(cluster_seqs, utterance_ids, speaker_ids):
        n_frames = len(c_seq)
        for w in words_by_utt.get(uid, []):
            i0 = max(0, math.ceil((float(w["start"]) - half) / step))
            i1 = min(n_frames, math.ceil((float(w["end"]) - half) / step))
            if i0 < i1:
                segments.append((c_seq[i0:i1], str(w["word"]), spk))
    return segments


def _split_by_offsets(flat: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [flat[int(offsets[i]) : int(offsets[i + 1])] for i in range(len(offsets) - 1)]


def _score_model(
    name: str,
    k: int,
    hz: float,
    cluster_seqs: list[np.ndarray],
    phone_seqs: list[np.ndarray],
    speaker_ids: list[str],
    utterance_ids: list[str],
    words_by_utt: dict[str, list[dict[str, Any]]],
    phone_vocab: list[str],
    frame_embeddings: list[np.ndarray] | None,
    cached_silhouette: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    word_segs = _extract_word_segments(cluster_seqs, utterance_ids, speaker_ids, words_by_utt, hz)
    # Only compute silhouette if not already computed for the same continuous embedding space
    emb_arg = frame_embeddings if cached_silhouette is None else None
    g5 = evaluate_gate5_disjointness_and_stability(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=speaker_ids,
        num_clusters=k,
        frame_embeddings=emb_arg,
        word_segments=word_segs,
        silence_label=0,
        phone_vocab=phone_vocab,
        seed=SEED,
        n_probe_splits=5,
        max_stability_pairs=2000,
    )
    if cached_silhouette is not None:
        g5["cross_speaker_phonetic_silhouette"] = cached_silhouette

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"GATE5 {name:<32s} | WCSR={g5['wrong_cell_shift_rate_overall']*100:5.2f}% | "
        f"MaxCol={g5['max_inter_phoneme_collision']:.3f} | "
        f"Sil={str(round(g5['cross_speaker_phonetic_silhouette'], 4)) if g5['cross_speaker_phonetic_silhouette'] is not None else 'null':>7s} | "
        f"WordSim={g5['across_speaker_word_dedup_edit_similarity']:.4f} | "
        f"Own={g5['unique_dominant_phone_ownership_rate']*100:5.1f}% ({elapsed}s)",
        flush=True,
    )
    return {
        "model": name,
        "k": int(k),
        "frame_rate_hz": float(hz),
        "runtime_sec": elapsed,
        "gate5": g5,
    }


def main() -> None:
    t_start = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    unseen_spks = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])

    npz_p0 = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    phone_vocab = [str(x) for x in npz_p0["base_phone_vocab"].tolist()]
    p0_utts = npz_p0["utterance_ids"].tolist()
    p0_spks = npz_p0["speaker_ids"].tolist()
    p0_offs = npz_p0["offsets"]
    p0_flat = npz_p0["base_phone_ids_flat"]

    test_indices = [i for i, s in enumerate(p0_spks) if str(s) in unseen_spks]
    test_utts = [str(p0_utts[i]) for i in test_indices]
    test_spks = [str(p0_spks[i]) for i in test_indices]
    oracle_seqs = [p0_flat[int(p0_offs[i]) : int(p0_offs[i + 1])] for i in test_indices]

    words_by_utt = _load_word_intervals(set(test_utts))
    results: list[dict[str, Any]] = []

    # 1. Oracle Phoneme Floor (K=41)
    results.append(
        _score_model(
            "Oracle Phoneme Floor", 41, 50.0, oracle_seqs, oracle_seqs, test_spks, test_utts, words_by_utt, phone_vocab, None
        )
    )

    # 2. EnCodec 24 kHz RVQ-1 (K=1024, 75 Hz)
    enc = np.load(CACHE_P1 / "encodec_rvq1" / "view_b_unseen_test_rvq1.npz", allow_pickle=False)
    results.append(
        _score_model(
            "EnCodec 24 kHz RVQ-1",
            1024,
            75.0,
            _split_by_offsets(enc["codes_flat"], enc["offsets"]),
            _split_by_offsets(enc["phones_flat"], enc["offsets"]),
            [str(x) for x in enc["speaker_ids"].tolist()],
            [str(x) for x in enc["utterance_ids"].tolist()],
            words_by_utt,
            phone_vocab,
            None,
        )
    )

    # 3. Kyutai Mimi L1 (K=2048, 12.5 Hz)
    mimi = np.load(CACHE_P1 / "mimi_l1" / "view_b_unseen_test_mimi_l1.npz", allow_pickle=False)
    results.append(
        _score_model(
            "Kyutai Mimi L1",
            2048,
            12.5,
            _split_by_offsets(mimi["codes_flat"], mimi["offsets"]),
            _split_by_offsets(mimi["phones_flat"], mimi["offsets"]),
            [str(x) for x in mimi["speaker_ids"].tolist()],
            [str(x) for x in mimi["utterance_ids"].tolist()],
            words_by_utt,
            phone_vocab,
            None,
        )
    )

    # 4. HuBERT-base L9 (K=100, 200, 500) + continuous 768-D embeddings
    hub_meta = np.load(CACHE_P1 / "hubert_l9" / "view_b_unseen_test_meta.npz", allow_pickle=False)
    hub_frames = np.load(CACHE_P1 / "hubert_l9" / "view_b_unseen_test_frames_l9.npy", mmap_mode="r")
    hub_offs = hub_meta["offsets"]
    hub_phones = _split_by_offsets(hub_meta["phones_flat"], hub_offs)
    hub_spks = [str(x) for x in hub_meta["speaker_ids"].tolist()]
    hub_utts = [str(x) for x in hub_meta["utterance_ids"].tolist()]
    hub_embs = [np.asarray(hub_frames[int(hub_offs[i]) : int(hub_offs[i + 1])], dtype=np.float32) for i in range(len(hub_utts))]
    hub_sil: float | None = None
    for k in (100, 200, 500):
        c_flat = np.load(CACHE_P1 / "hubert_l9" / f"view_b_unseen_test_k{k}_ids.npy")
        r = _score_model(
            f"HuBERT-base L9 k-means (K={k})",
            k,
            50.0,
            _split_by_offsets(c_flat, hub_offs),
            hub_phones,
            hub_spks,
            hub_utts,
            words_by_utt,
            phone_vocab,
            hub_embs,
            cached_silhouette=hub_sil,
        )
        hub_sil = r["gate5"]["cross_speaker_phonetic_silhouette"]
        results.append(r)
    del hub_embs

    # 5. WavLM-base+ L11 (K=100, 200, 500) + continuous 768-D embeddings
    wav_meta = np.load(CACHE_P1 / "wavlm_l11" / "view_b_unseen_test_meta.npz", allow_pickle=False)
    wav_frames = np.load(CACHE_P1 / "wavlm_l11" / "view_b_unseen_test_frames_l11.npy", mmap_mode="r")
    wav_offs = wav_meta["offsets"]
    wav_phones = _split_by_offsets(wav_meta["phones_flat"], wav_offs)
    wav_spks = [str(x) for x in wav_meta["speaker_ids"].tolist()]
    wav_utts = [str(x) for x in wav_meta["utterance_ids"].tolist()]
    wav_embs = [np.asarray(wav_frames[int(wav_offs[i]) : int(wav_offs[i + 1])], dtype=np.float32) for i in range(len(wav_utts))]
    wav_sil: float | None = None
    for k in (100, 200, 500):
        c_flat = np.load(CACHE_P1 / "wavlm_l11" / f"view_b_unseen_test_k{k}_ids.npy")
        r = _score_model(
            f"WavLM-base+ L11 k-means (K={k})",
            k,
            50.0,
            _split_by_offsets(c_flat, wav_offs),
            wav_phones,
            wav_spks,
            wav_utts,
            words_by_utt,
            phone_vocab,
            wav_embs,
            cached_silhouette=wav_sil,
        )
        wav_sil = r["gate5"]["cross_speaker_phonetic_silhouette"]
        results.append(r)
    del wav_embs

    # 6. Phase 2A Spin Pilot (K=200) + continuous 256-D embeddings
    sp_meta = np.load(CACHE_P2 / "spin_k200_test_meta.npz", allow_pickle=False)
    sp_frames = np.load(CACHE_P2 / "spin_k200_test_frames.npy", mmap_mode="r")
    sp_offs = sp_meta["offsets"]
    sp_utts = [str(x) for x in sp_meta["utterance_ids"].tolist()]
    sp_spks = [str(x) for x in sp_meta["speaker_ids"].tolist()]
    sp_embs = [np.asarray(sp_frames[int(sp_offs[i]) : int(sp_offs[i + 1])], dtype=np.float32) for i in range(len(sp_utts))]
    results.append(
        _score_model(
            "Phase 2A Spin Pilot (K=200)",
            200,
            50.0,
            _split_by_offsets(sp_meta["cluster_ids_flat"], sp_offs),
            _split_by_offsets(sp_meta["phones_flat"], sp_offs),
            sp_spks,
            sp_utts,
            words_by_utt,
            phone_vocab,
            sp_embs,
        )
    )

    hub200 = next(r["gate5"] for r in results if r["model"] == "HuBERT-base L9 k-means (K=200)")
    spin200 = next(r["gate5"] for r in results if r["model"] == "Phase 2A Spin Pilot (K=200)")

    def _delta(key: str) -> float | None:
        v1, v2 = spin200[key], hub200[key]
        return round(float(v1 - v2), 6) if (v1 is not None and v2 is not None) else None

    scoreboard = {
        "eval_split": "View B unseen_test (24 speakers, 1,584 utterances)",
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "models": results,
        "spin_vs_hubert_k200_deltas": {
            "wcsr_overall_delta": _delta("wrong_cell_shift_rate_overall"),
            "wcsr_macro_delta": _delta("wrong_cell_shift_rate_macro"),
            "mean_collision_delta": _delta("mean_inter_phoneme_collision"),
            "max_collision_delta": _delta("max_inter_phoneme_collision"),
            "cross_spk_silhouette_delta": _delta("cross_speaker_phonetic_silhouette"),
            "within_mode_agree_delta": _delta("within_speaker_phone_mode_agreement"),
            "across_mode_agree_delta": _delta("across_speaker_phone_mode_agreement"),
            "phone_dedup_edit_sim_delta": _delta("phone_segment_dedup_edit_similarity"),
            "word_dedup_edit_sim_delta": _delta("across_speaker_word_dedup_edit_similarity"),
            "unique_ownership_delta": _delta("unique_dominant_phone_ownership_rate"),
            "exclusivity_delta": _delta("mean_dominant_cluster_exclusivity"),
        },
    }
    OUT_JSON_PATH.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

    # Append/replace Section 5 in Docs/WORKSTATION_PROOF_PACKET.md
    packet_text = PACKET_PATH.read_text(encoding="utf-8")
    marker = "\n## 5. Gate 5:"
    if marker in packet_text:
        packet_text = packet_text[: packet_text.index(marker)].rstrip() + "\n"

    lines = [
        "",
        "## 5. Gate 5: High-D Phonetic Disjointness, Repetition Stability & Ownership",
        "",
        "| Model | WCSR % | Macro WCSR % | Mean Coll. | Max Coll. | Cross-Spk Sil | Within Mode | Across Mode | Ph Dedup Sim | Word Dedup Sim | Unique Own % | Exclusivity |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        g5 = r["gate5"]
        sil_str = f"{g5['cross_speaker_phonetic_silhouette']:.4f}" if g5["cross_speaker_phonetic_silhouette"] is not None else "—"
        w_str = f"{g5['across_speaker_word_dedup_edit_similarity']:.4f}" if g5["across_speaker_word_dedup_edit_similarity"] is not None else "—"
        lines.append(
            f"| {r['model']} | {g5['wrong_cell_shift_rate_overall']*100:.2f} | "
            f"{g5['wrong_cell_shift_rate_macro']*100:.2f} | "
            f"{g5['mean_inter_phoneme_collision']:.4f} | {g5['max_inter_phoneme_collision']:.4f} | "
            f"{sil_str} | {g5['within_speaker_phone_mode_agreement']:.4f} | "
            f"{g5['across_speaker_phone_mode_agreement']:.4f} | "
            f"{g5['phone_segment_dedup_edit_similarity']:.4f} | {w_str} | "
            f"{g5['unique_dominant_phone_ownership_rate']*100:.1f} | "
            f"{g5['mean_dominant_cluster_exclusivity']:.4f} |"
        )

    d = scoreboard["spin_vs_hubert_k200_deltas"]
    lines.extend([
        "",
        "### Phase 2A Spin Pilot (`K=200`) vs. Frozen HuBERT-L9 (`K=200`) — Gate 5 Deltas & Worst Collisions",
        "",
        f"- **Wrong-Cell Shift Rate (Overall / Macro):** `{spin200['wrong_cell_shift_rate_overall']*100:.2f}% / {spin200['wrong_cell_shift_rate_macro']*100:.2f}%` vs. `{hub200['wrong_cell_shift_rate_overall']*100:.2f}% / {hub200['wrong_cell_shift_rate_macro']*100:.2f}%` (**{d['wcsr_overall_delta']*100:+.2f} pp / {d['wcsr_macro_delta']*100:+.2f} pp**)",
        f"- **Inter-Phoneme Collision (Mean / Max):** `{spin200['mean_inter_phoneme_collision']:.4f} / {spin200['max_inter_phoneme_collision']:.4f}` vs. `{hub200['mean_inter_phoneme_collision']:.4f} / {hub200['max_inter_phoneme_collision']:.4f}` (**{d['mean_collision_delta']:+.4f} / {d['max_collision_delta']:+.4f}**)",
        f"- **Cross-Speaker Phonetic Silhouette:** `{spin200['cross_speaker_phonetic_silhouette']:.4f}` vs. `{hub200['cross_speaker_phonetic_silhouette']:.4f}` (**{d['cross_spk_silhouette_delta']:+.4f}**)",
        f"- **Within / Across Mode Agreement:** `{spin200['within_speaker_phone_mode_agreement']:.4f} / {spin200['across_speaker_phone_mode_agreement']:.4f}` vs. `{hub200['within_speaker_phone_mode_agreement']:.4f} / {hub200['across_speaker_phone_mode_agreement']:.4f}` (**{d['within_mode_agree_delta']:+.4f} / {d['across_mode_agree_delta']:+.4f}**)",
        f"- **Phoneme / Repeated-Word Dedup Edit Similarity (`{spin200['n_evaluated_repeated_words']}` words):** `{spin200['phone_segment_dedup_edit_similarity']:.4f} / {spin200['across_speaker_word_dedup_edit_similarity']:.4f}` vs. `{hub200['phone_segment_dedup_edit_similarity']:.4f} / {hub200['across_speaker_word_dedup_edit_similarity']:.4f}` (**{d['phone_dedup_edit_sim_delta']:+.4f} / {d['word_dedup_edit_sim_delta']:+.4f}**)",
        f"- **Unique Dominant Phone Ownership / Exclusivity:** `{spin200['unique_dominant_phone_ownership_rate']*100:.1f}% / {spin200['mean_dominant_cluster_exclusivity']:.4f}` vs. `{hub200['unique_dominant_phone_ownership_rate']*100:.1f}% / {hub200['mean_dominant_cluster_exclusivity']:.4f}` (**{d['unique_ownership_delta']*100:+.1f} pp / {d['exclusivity_delta']:+.4f}**)",
        f"- **Top-3 Worst Colliding Phoneme Pairs (Frozen HuBERT-L9 K=200):** "
        + ", ".join(f"`{p['phone_a']}–{p['phone_b']}` ({p['overlap']:.4f})" for p in hub200["worst_colliding_phone_pairs"]),
        f"- **Top-3 Worst Colliding Phoneme Pairs (Phase 2A Spin Pilot K=200):** "
        + ", ".join(f"`{p['phone_a']}–{p['phone_b']}` ({p['overlap']:.4f})" for p in spin200["worst_colliding_phone_pairs"]),
    ])

    PACKET_PATH.write_text(packet_text + "\n".join(lines) + "\n", encoding="utf-8")
    print("GATE5_SCOREBOARD_SAVED:", OUT_JSON_PATH)


if __name__ == "__main__":
    main()
