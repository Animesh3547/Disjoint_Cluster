"""Automated speaker-leakage, audio-format, and 50 Hz alignment integrity tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
METADATA_CSV_PATH = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_metadata.csv"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"
AUDIT_JSON_PATH = ROOT_DIR / "outputs" / "phase0" / "phase0_audit.json"


def test_speaker_disjoint_splits() -> None:
    """Assert zero speaker overlap in View B and sex-balanced 16/24 counts."""
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    view_a = manifest["views"]["pretrained_unseen_40"]
    assert view_a["unseen_test"]["n_speakers"] == 40

    view_b = manifest["views"]["local_kmeans_disjoint_16_24"]
    fit_speakers = set(view_b["fit"]["speaker_ids"])
    unseen_speakers = set(view_b["unseen_test"]["speaker_ids"])

    assert len(fit_speakers) == 16
    assert len(unseen_speakers) == 24
    assert len(fit_speakers & unseen_speakers) == 0
    assert fit_speakers | unseen_speakers == set(view_a["unseen_test"]["speaker_ids"])
    assert view_b["fit"]["sex_counts"] == {"M": 8, "F": 8}
    assert view_b["unseen_test"]["sex_counts"] == {"M": 12, "F": 12}

    # Check utterance-level speaker disjointness in metadata
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"speaker_id": str})
    fit_utts = set(df[df["speaker_id"].isin(fit_speakers)]["utterance_id"])
    test_utts = set(df[df["speaker_id"].isin(unseen_speakers)]["utterance_id"])
    assert len(fit_utts & test_utts) == 0


def test_processed_wavs_16khz_mono_and_alignment_lengths() -> None:
    """Assert 0 missing WAVs, 100% 16 kHz PCM_16 mono, and exact 50 Hz frame-length match."""
    assert METADATA_CSV_PATH.exists(), f"Missing metadata CSV: {METADATA_CSV_PATH}"
    assert ALIGNMENT_NPZ_PATH.exists(), f"Missing alignments NPZ: {ALIGNMENT_NPZ_PATH}"

    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    npz = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)

    npz_utts = npz["utterance_ids"].tolist()
    assert npz_utts == df["utterance_id"].tolist()

    offsets = npz["offsets"]
    n_frames_npz = npz["n_frames"]
    base_flat = npz["base_phone_ids_flat"]
    raw_flat = npz["raw_phone_ids_flat"]

    assert len(base_flat) == len(raw_flat) == int(offsets[-1])

    for idx, row in enumerate(df.itertuples(index=False)):
        wav_path = ROOT_DIR / row.wav_path
        assert wav_path.exists(), f"Missing WAV on disk: {wav_path}"

        info = sf.info(wav_path)
        assert info.samplerate == 16000, f"{wav_path} samplerate={info.samplerate}"
        assert info.channels == 1, f"{wav_path} channels={info.channels}"
        assert info.subtype == "PCM_16", f"{wav_path} subtype={info.subtype}"

        expected_frames = math.floor((info.frames - 400) / 320) + 1
        aligned_len = int(offsets[idx + 1] - offsets[idx])
        assert aligned_len == expected_frames == int(row.n_frames) == int(n_frames_npz[idx])


def test_real_data_oracle_audit_passed() -> None:
    """Verify the saved Phase 0 real-data oracle smoke check passes Gate 1 & Gate 3."""
    assert AUDIT_JSON_PATH.exists(), f"Missing audit JSON: {AUDIT_JSON_PATH}"
    audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))

    oracle = audit["oracle_smoke_check_view_b"]
    assert oracle["gate1_zero_overlap"]["zero_overlap_verified"] is True
    assert abs(oracle["gate3_phonetic_grouping"]["pnmi"] - 1.0) < 1e-6
    assert abs(oracle["gate3_phonetic_grouping"]["ami"] - 1.0) < 1e-6
    assert abs(oracle["gate3_phonetic_grouping"]["ari"] - 1.0) < 1e-6
    assert audit["mrt_status"]["status"] in {"awaiting_raw_files", "ready"}
