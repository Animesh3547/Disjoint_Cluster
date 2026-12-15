"""Phase 0 data ingestion, 50 Hz alignment mapping, split manifest, and oracle smoke check.

Implements:
  1. LibriSpeech dev-clean ingestion from gilkeyio/librispeech-alignments parquet
     using soundfile (no ffmpeg dependency) into 16 kHz 16-bit PCM mono WAVs.
  2. Mapping of MFA phoneme intervals onto HuBERT's 50 Hz (20 ms) frame grid:
       n_frames = floor((n_samples - 400) / 320) + 1
     with frame i centered at t_i = (i * 320 + 200) / 16000.0 seconds.
  3. Dual speaker-disjoint split manifest (configs/phase0_split_manifest.json):
       - View A: pretrained_unseen_40 (all 40 speakers unseen test)
       - View B: local_kmeans_disjoint_16_24 (16 fit / 24 unseen_test, sex-stratified)
     plus conditional audit of data/raw/mrt/.
  4. Real-data oracle smoke check against src/eval_stage1.py on View B's 24 unseen
     test speakers, saved to outputs/phase0/phase0_audit.json.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold, train_test_split

from eval_stage1 import evaluate_stage1

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_LIBRISPEECH_DIR = ROOT_DIR / "data" / "raw" / "librispeech"
PARQUET_REL_PATH = "data/dev_clean-00000-of-00001.parquet"
PARQUET_LOCAL_PATH = RAW_LIBRISPEECH_DIR / PARQUET_REL_PATH

PROCESSED_WAV_DIR = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_16k"
METADATA_CSV_PATH = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_metadata.csv"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"

RAW_MRT_DIR = ROOT_DIR / "data" / "raw" / "mrt"
PROCESSED_MRT_DIR = ROOT_DIR / "data" / "processed" / "mrt_16k"

MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
AUDIT_JSON_PATH = ROOT_DIR / "outputs" / "phase0" / "phase0_audit.json"

TARGET_SR = 16000
HUBERT_WIN_SAMPLES = 400
HUBERT_HOP_SAMPLES = 320
SEED = 42


def compute_hubert_num_frames(n_samples: int) -> int:
    """Exact HuBERT CNN feature-extractor 50 Hz frame count formula at 16 kHz."""
    if n_samples < HUBERT_WIN_SAMPLES:
        return 0
    return math.floor((n_samples - HUBERT_WIN_SAMPLES) / HUBERT_HOP_SAMPLES) + 1


def normalize_phone(phone: str, strip_stress: bool) -> str:
    """Normalize ARPAbet / MFA phone labels; map silence markers to SIL."""
    token = phone.strip().upper()
    if token in {"", "SIL", "SP", "<SIL>"}:
        return "SIL"
    if token == "SPN":
        return "SPN"
    if strip_stress:
        return re.sub(r"[0-9]+$", "", token)
    return token


def ensure_dev_clean_parquet() -> Path:
    """Return path to dev-clean parquet shard, downloading only that shard if absent."""
    if PARQUET_LOCAL_PATH.exists() and PARQUET_LOCAL_PATH.stat().st_size > 0:
        return PARQUET_LOCAL_PATH

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download, list_repo_files

    repo_id = "gilkeyio/librispeech-alignments"
    candidates = [
        f
        for f in list_repo_files(repo_id, repo_type="dataset")
        if "dev_clean" in f.lower() and f.endswith(".parquet")
    ]
    if not candidates:
        raise FileNotFoundError(f"No dev_clean parquet file found in {repo_id}")

    RAW_LIBRISPEECH_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=candidates[0],
        repo_type="dataset",
        local_dir=str(RAW_LIBRISPEECH_DIR),
    )
    return Path(downloaded)


def standardize_audio_to_16k_mono(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode audio bytes via soundfile and convert to 16 kHz mono float32."""
    samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        samples = resample_poly(samples, TARGET_SR // g, sr // g).astype(np.float32)
        sr = TARGET_SR
    return np.asarray(samples, dtype=np.float32), sr


def map_phonemes_to_50hz_frames(
    phoneme_events: list[dict[str, Any]],
    n_frames: int,
) -> tuple[list[str], list[str]]:
    """Map MFA (start, end, phoneme) intervals onto discrete 20 ms HuBERT frame centers."""
    raw_seq = ["SIL"] * n_frames
    base_seq = ["SIL"] * n_frames

    for ev in phoneme_events:
        start = float(ev["start"])
        end = float(ev["end"])
        raw_ph = normalize_phone(str(ev["phoneme"]), strip_stress=False)
        base_ph = normalize_phone(str(ev["phoneme"]), strip_stress=True)

        # Frame i center is (i * 320 + 200) / 16000 = 0.02 * i + 0.0125 s
        i_start = max(0, math.ceil((start - 0.0125) / 0.02))
        i_end = min(n_frames, math.ceil((end - 0.0125) / 0.02))

        if i_start < i_end:
            for idx in range(i_start, i_end):
                raw_seq[idx] = raw_ph
                base_seq[idx] = base_ph
        else:
            mid_idx = round((0.5 * (start + end) - 0.0125) / 0.02)
            if 0 <= mid_idx < n_frames and raw_seq[mid_idx] == "SIL":
                raw_seq[mid_idx] = raw_ph
                base_seq[mid_idx] = base_ph

    return raw_seq, base_seq


def ingest_librispeech_dev_clean(parquet_path: Path) -> dict[str, Any]:
    """Ingest dev-clean audio + alignments, write WAVs, metadata CSV, and 50 Hz .npz."""
    PROCESSED_WAV_DIR.mkdir(parents=True, exist_ok=True)
    ALIGNMENT_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(parquet_path)
    n_total_rows = table.num_rows

    metadata_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, str]] = []

    raw_seqs_per_utt: list[list[str]] = []
    base_seqs_per_utt: list[list[str]] = []
    utt_ids: list[str] = []
    spk_ids: list[str] = []

    raw_vocab_set: set[str] = {"SIL"}
    base_vocab_set: set[str] = {"SIL"}

    for batch in table.to_batches(max_chunksize=256):
        for row in batch.to_pylist():
            utt_id = str(row["id"])
            spk_id = utt_id.split("-")[0]
            sex = str(row["sex"]).strip().upper()
            phonemes = row.get("phonemes") or []

            if len(phonemes) == 0:
                dropped_rows.append({"utterance_id": utt_id, "reason": "empty_phonemes"})
                continue

            audio_dict = row.get("audio") or {}
            audio_bytes = audio_dict.get("bytes")
            if not audio_bytes:
                dropped_rows.append({"utterance_id": utt_id, "reason": "missing_audio_bytes"})
                continue

            samples, sr = standardize_audio_to_16k_mono(audio_bytes)
            n_samples = len(samples)
            n_frames = compute_hubert_num_frames(n_samples)
            if n_frames <= 0:
                dropped_rows.append({"utterance_id": utt_id, "reason": "too_short_lt_400_samples"})
                continue

            wav_rel_path = Path("data/processed/librispeech_dev_clean_16k") / f"{utt_id}.wav"
            wav_abs_path = ROOT_DIR / wav_rel_path
            sf.write(wav_abs_path, samples, sr, subtype="PCM_16")

            raw_seq, base_seq = map_phonemes_to_50hz_frames(phonemes, n_frames)
            raw_vocab_set.update(raw_seq)
            base_vocab_set.update(base_seq)

            raw_seqs_per_utt.append(raw_seq)
            base_seqs_per_utt.append(base_seq)
            utt_ids.append(utt_id)
            spk_ids.append(spk_id)

            duration_sec = n_samples / float(sr)
            metadata_rows.append(
                {
                    "utterance_id": utt_id,
                    "speaker_id": spk_id,
                    "sex": sex,
                    "duration_sec": round(duration_sec, 6),
                    "n_frames": int(n_frames),
                    "n_phonemes": int(len(phonemes)),
                    "wav_path": wav_rel_path.as_posix(),
                }
            )

    df = pd.DataFrame(metadata_rows).sort_values("utterance_id").reset_index(drop=True)
    df.to_csv(METADATA_CSV_PATH, index=False)

    # Reorder alignment arrays to match sorted metadata CSV order
    idx_by_utt = {u: i for i, u in enumerate(utt_ids)}
    ordered_indices = [idx_by_utt[u] for u in df["utterance_id"].tolist()]

    base_vocab = ["SIL"] + sorted(p for p in base_vocab_set if p != "SIL")
    raw_vocab = ["SIL"] + sorted(p for p in raw_vocab_set if p != "SIL")
    base_to_id = {p: i for i, p in enumerate(base_vocab)}
    raw_to_id = {p: i for i, p in enumerate(raw_vocab)}

    flat_base: list[int] = []
    flat_raw: list[int] = []
    offsets = [0]
    for orig_idx in ordered_indices:
        b_ids = [base_to_id[p] for p in base_seqs_per_utt[orig_idx]]
        r_ids = [raw_to_id[p] for p in raw_seqs_per_utt[orig_idx]]
        flat_base.extend(b_ids)
        flat_raw.extend(r_ids)
        offsets.append(len(flat_base))

    np.savez_compressed(
        ALIGNMENT_NPZ_PATH,
        utterance_ids=np.asarray(df["utterance_id"].tolist(), dtype=str),
        speaker_ids=np.asarray(df["speaker_id"].tolist(), dtype=str),
        n_frames=df["n_frames"].to_numpy(dtype=np.int32),
        offsets=np.asarray(offsets, dtype=np.int64),
        base_phone_ids_flat=np.asarray(flat_base, dtype=np.int32),
        raw_phone_ids_flat=np.asarray(flat_raw, dtype=np.int32),
        base_phone_vocab=np.asarray(base_vocab, dtype=str),
        raw_phone_vocab=np.asarray(raw_vocab, dtype=str),
    )

    total_frames = int(df["n_frames"].sum())
    sil_frames = int(np.sum(np.asarray(flat_base, dtype=np.int32) == 0))
    speech_frames = total_frames - sil_frames

    return {
        "df": df,
        "base_vocab": base_vocab,
        "raw_vocab": raw_vocab,
        "n_raw_rows": n_total_rows,
        "n_ingested": len(df),
        "dropped_rows": dropped_rows,
        "total_frames": total_frames,
        "speech_frames": speech_frames,
        "silence_frames": sil_frames,
        "speech_frame_coverage": float(speech_frames / total_frames) if total_frames > 0 else 0.0,
    }


def _summarize_split(df: pd.DataFrame, speakers: list[str]) -> dict[str, Any]:
    sub = df[df["speaker_id"].isin(speakers)]
    spk_sex = sub.groupby("speaker_id")["sex"].first().to_dict()
    return {
        "speaker_ids": sorted(speakers),
        "n_speakers": len(speakers),
        "sex_counts": {
            "M": int(sum(1 for s in spk_sex.values() if s == "M")),
            "F": int(sum(1 for s in spk_sex.values() if s == "F")),
        },
        "n_utterances": int(len(sub)),
        "total_duration_sec": round(float(sub["duration_sec"].sum()), 3),
        "total_hours": round(float(sub["duration_sec"].sum() / 3600.0), 4),
    }


def audit_mrt_directory() -> dict[str, Any]:
    """Conditionally ingest MRT WAVs if present, or report awaiting_raw_files cleanly."""
    wav_files = sorted(RAW_MRT_DIR.rglob("*.wav")) if RAW_MRT_DIR.exists() else []
    if not wav_files:
        return {
            "status": "awaiting_raw_files",
            "expected_dir": "data/raw/mrt/",
            "wav_count": 0,
        }

    PROCESSED_MRT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for wav_path in wav_files:
        data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != TARGET_SR:
            g = math.gcd(sr, TARGET_SR)
            data = resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
            sr = TARGET_SR
        out_path = PROCESSED_MRT_DIR / wav_path.name
        sf.write(out_path, data, sr, subtype="PCM_16")
        stem_parts = wav_path.stem.split("_")
        spk = stem_parts[0] if len(stem_parts) >= 2 else wav_path.parent.name
        word = stem_parts[-1]
        records.append({
            "speaker_id": spk,
            "word": word,
            "duration_sec": len(data) / float(sr),
            "wav_path": out_path.relative_to(ROOT_DIR).as_posix(),
        })

    mrt_df = pd.DataFrame(records)
    speakers = sorted(mrt_df["speaker_id"].unique().tolist())
    avg_dur = float(mrt_df["duration_sec"].mean())
    carrier_flag = avg_dur >= 1.4

    loso_folds = [
        {
            "fold": idx,
            "train_speakers": [s for s in speakers if s != spk],
            "test_speakers": [spk],
        }
        for idx, spk in enumerate(speakers)
    ]

    l3so_folds: list[dict[str, Any]] = []
    if len(speakers) >= 3:
        n_groups = max(1, len(speakers) // 3)
        for fold_idx in range(min(3, n_groups)):
            test_spks = speakers[fold_idx * 3 : (fold_idx + 1) * 3]
            train_spks = [s for s in speakers if s not in set(test_spks)]
            assert set(train_spks).isdisjoint(set(test_spks))
            l3so_folds.append({
                "fold": fold_idx,
                "train_speakers": train_spks,
                "test_speakers": test_spks,
            })

    return {
        "status": "ready",
        "expected_dir": "data/raw/mrt/",
        "processed_dir": "data/processed/mrt_16k/",
        "n_speakers": len(speakers),
        "n_utterances": len(mrt_df),
        "n_unique_words": int(mrt_df["word"].nunique()),
        "avg_duration_sec": round(avg_dur, 4),
        "carrier_sentence_suspected": bool(carrier_flag),
        "keyword_cropping_recommended": bool(carrier_flag),
        "loso_9fold": loso_folds,
        "leave_three_speakers_out_3fold": l3so_folds,
    }


def build_split_manifest(df: pd.DataFrame, mrt_audit: dict[str, Any]) -> dict[str, Any]:
    """Create View A & View B speaker-disjoint splits with mathematical overlap assertions."""
    spk_table = (
        df.groupby("speaker_id", as_index=False)["sex"]
        .first()
        .sort_values("speaker_id")
        .reset_index(drop=True)
    )
    all_speakers = spk_table["speaker_id"].tolist()
    all_sex = spk_table["sex"].tolist()

    fit_speakers, unseen_test_speakers = train_test_split(
        all_speakers,
        train_size=16,
        test_size=24,
        stratify=all_sex,
        random_state=SEED,
    )
    fit_speakers = sorted(fit_speakers)
    unseen_test_speakers = sorted(unseen_test_speakers)

    overlap = set(fit_speakers) & set(unseen_test_speakers)
    assert len(overlap) == 0, f"Speaker leakage detected: {overlap}"
    assert set(fit_speakers) | set(unseen_test_speakers) == set(all_speakers)

    manifest = {
        "seed": SEED,
        "frame_grid_formula": "n_frames = floor((n_samples - 400) / 320) + 1",
        "frame_rate_hz": 50.0,
        "dataset": {
            "name": "gilkeyio/librispeech-alignments (dev-clean)",
            "parquet_path": PARQUET_REL_PATH,
            "metadata_csv": METADATA_CSV_PATH.relative_to(ROOT_DIR).as_posix(),
            "alignment_npz": ALIGNMENT_NPZ_PATH.relative_to(ROOT_DIR).as_posix(),
            "total_speakers": len(all_speakers),
            "total_utterances": int(len(df)),
            "total_hours": round(float(df["duration_sec"].sum() / 3600.0), 4),
        },
        "views": {
            "pretrained_unseen_40": {
                "description": "All 40 dev-clean speakers reserved as strictly unseen test speakers.",
                "uniform_chance_floor": round(1.0 / len(all_speakers), 6),
                "unseen_test": _summarize_split(df, all_speakers),
            },
            "local_kmeans_disjoint_16_24": {
                "description": "Sex-stratified 16 fit / 24 unseen_test speaker-disjoint split (seed=42).",
                "zero_overlap_verified": True,
                "speaker_overlap_count": 0,
                "uniform_chance_floor": round(1.0 / len(unseen_test_speakers), 6),
                "fit": _summarize_split(df, fit_speakers),
                "unseen_test": _summarize_split(df, unseen_test_speakers),
            },
        },
        "mrt": mrt_audit,
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def run_oracle_smoke_check(manifest: dict[str, Any]) -> dict[str, Any]:
    """Run real-data ground-truth base-phoneme oracle check on View B's 24 unseen speakers."""
    npz = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    utt_ids = npz["utterance_ids"]
    spk_ids = npz["speaker_ids"]
    offsets = npz["offsets"]
    base_flat = npz["base_phone_ids_flat"]
    base_vocab = npz["base_phone_vocab"]

    unseen_set = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])

    cluster_seqs: list[np.ndarray] = []
    phone_seqs: list[np.ndarray] = []
    test_speakers: list[str] = []

    for idx in range(len(utt_ids)):
        spk = str(spk_ids[idx])
        if spk not in unseen_set:
            continue
        seq = base_flat[int(offsets[idx]) : int(offsets[idx + 1])]
        cluster_seqs.append(seq)
        phone_seqs.append(seq)
        test_speakers.append(spk)

    report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=test_speakers,
        num_clusters=len(base_vocab),
        frame_rate_hz=50.0,
        seed=SEED,
        n_probe_splits=5,
        max_abx_triplets=1000,
    )
    return report


def main() -> None:
    t0 = time.perf_counter()
    parquet_path = ensure_dev_clean_parquet()
    ingest_stats = ingest_librispeech_dev_clean(parquet_path)
    mrt_audit = audit_mrt_directory()
    manifest = build_split_manifest(ingest_stats["df"], mrt_audit)
    oracle_report = run_oracle_smoke_check(manifest)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    audit = {
        "runtime_sec": elapsed_sec,
        "seed": SEED,
        "frame_grid_formula": "n_frames = floor((n_samples - 400) / 320) + 1",
        "librispeech_dev_clean": {
            "raw_rows": ingest_stats["n_raw_rows"],
            "ingested_utterances": ingest_stats["n_ingested"],
            "dropped_utterances": ingest_stats["dropped_rows"],
            "n_speakers": manifest["dataset"]["total_speakers"],
            "total_hours": manifest["dataset"]["total_hours"],
            "total_frames": ingest_stats["total_frames"],
            "speech_frames": ingest_stats["speech_frames"],
            "silence_frames": ingest_stats["silence_frames"],
            "speech_frame_coverage": round(ingest_stats["speech_frame_coverage"], 6),
            "n_base_phones": len(ingest_stats["base_vocab"]),
            "n_raw_phones": len(ingest_stats["raw_vocab"]),
            "base_phone_vocab": ingest_stats["base_vocab"],
        },
        "split_verification": {
            "view_a_unseen_speakers": manifest["views"]["pretrained_unseen_40"]["unseen_test"]["n_speakers"],
            "view_b_fit_speakers": manifest["views"]["local_kmeans_disjoint_16_24"]["fit"]["n_speakers"],
            "view_b_unseen_test_speakers": manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["n_speakers"],
            "view_b_speaker_overlap": 0,
        },
        "mrt_status": mrt_audit,
        "oracle_smoke_check_view_b": oracle_report,
    }

    AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(
        f"PHASE0_DONE in {elapsed_sec}s | "
        f"speakers={manifest['dataset']['total_speakers']} | "
        f"utts={ingest_stats['n_ingested']} | "
        f"hours={manifest['dataset']['total_hours']} | "
        f"PNMI={oracle_report['gate3_phonetic_grouping']['pnmi']:.6f} | "
        f"linear_spk_probe={oracle_report['gate2_speaker_erasure']['linear_probe_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
