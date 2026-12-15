"""Phase 1A Baseline 2: Frozen EnCodec 24 kHz (RVQ-1 Floor, 75 Hz, K=1024).

Resamples View B's 24 unseen_test speakers (1,584 utterances) from 16 kHz to
24 kHz using scipy.signal.resample_poly(audio, 3, 2), extracts Layer-1 (RVQ-1)
discrete codes on Intel Arc XPU (with CPU fallback), maps Phase 0 phoneme
intervals onto EnCodec's 75 Hz frame center grid, and evaluates via
src/eval_stage1.py.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, EncodecModel

from eval_stage1 import evaluate_stage1

ROOT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
METADATA_CSV_PATH = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_metadata.csv"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"
PARQUET_PATH = ROOT_DIR / "data" / "raw" / "librispeech" / "data" / "dev_clean-00000-of-00001.parquet"

LOCAL_ENCODEC_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "models" / "encodec_24khz"
CACHE_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "encodec_rvq1"
RESULTS_JSON_PATH = ROOT_DIR / "outputs" / "phase1" / "encodec_rvq1_results.json"

SEED = 42
ENCODEC_SR = 24000
ENCODEC_HOP_SAMPLES = 320
ENCODEC_FRAME_RATE_HZ = 75.0
NUM_CLUSTERS = 1024


def get_active_device() -> tuple[str, str]:
    """Return (device_str, human_readable_device_name) preferring Intel XPU."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", str(torch.xpu.get_device_name(0))
    return "cpu", "CPU_FALLBACK"


def clear_device_cache(device: str) -> None:
    """Free device memory cache when running on XPU."""
    if device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
        torch.xpu.empty_cache()


def load_encodec(device: str) -> tuple[AutoProcessor, EncodecModel]:
    """Load frozen EnCodec 24 kHz processor and model onto target device."""
    model_source = str(LOCAL_ENCODEC_DIR) if (LOCAL_ENCODEC_DIR / "model.safetensors").exists() else "facebook/encodec_24khz"
    local_only = model_source == str(LOCAL_ENCODEC_DIR)
    processor = AutoProcessor.from_pretrained(model_source, local_files_only=local_only)
    model = EncodecModel.from_pretrained(model_source, local_files_only=local_only)
    model.to(device)
    model.eval()
    return processor, model


def load_base_phone_events_and_vocab() -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Load raw MFA phoneme timestamp intervals from Phase 0 parquet and base vocab."""
    npz = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    base_vocab = [str(x) for x in npz["base_phone_vocab"].tolist()]
    base_to_id = {p: i for i, p in enumerate(base_vocab)}

    table = pq.read_table(PARQUET_PATH, columns=["id", "phonemes"])
    events_by_utt: dict[str, list[dict[str, Any]]] = {}
    for batch in table.to_batches(max_chunksize=512):
        for row in batch.to_pylist():
            events_by_utt[str(row["id"])] = row["phonemes"] or []
    return events_by_utt, base_to_id


def normalize_base_phone(phone: str) -> str:
    """Strip ARPAbet stress digits and normalize silence markers."""
    import re

    token = phone.strip().upper()
    if token in {"", "SIL", "SP", "<SIL>"}:
        return "SIL"
    if token == "SPN":
        return "SPN"
    return re.sub(r"[0-9]+$", "", token)


def map_phonemes_to_75hz_frames(
    phoneme_events: list[dict[str, Any]],
    n_frames: int,
    base_to_id: dict[str, int],
) -> np.ndarray:
    """Map phoneme intervals onto EnCodec's 75 Hz frame centers t_i = (i + 0.5) / 75.0."""
    sil_id = base_to_id["SIL"]
    seq = np.full(n_frames, sil_id, dtype=np.int32)
    step = 1.0 / ENCODEC_FRAME_RATE_HZ
    half_step = 0.5 * step

    for ev in phoneme_events:
        start = float(ev["start"])
        end = float(ev["end"])
        ph_id = base_to_id[normalize_base_phone(str(ev["phoneme"]))]
        i_start = max(0, math.ceil((start - half_step) / step))
        i_end = min(n_frames, math.ceil((end - half_step) / step))
        if i_start < i_end:
            seq[i_start:i_end] = ph_id
        else:
            mid_idx = round((0.5 * (start + end) - half_step) / step)
            if 0 <= mid_idx < n_frames and seq[mid_idx] == sil_id:
                seq[mid_idx] = ph_id
    return seq


def extract_rvq1_codes(
    df_split: pd.DataFrame,
    events_by_utt: dict[str, list[dict[str, Any]]],
    base_to_id: dict[str, int],
    model: EncodecModel,
    device: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Extract EnCodec RVQ-1 codes and aligned 75 Hz phone IDs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "view_b_unseen_test_rvq1.npz"
    expected_utts = df_split["utterance_id"].tolist()

    if use_cache and cache_file.exists():
        npz = np.load(cache_file, allow_pickle=False)
        if npz["utterance_ids"].tolist() == expected_utts:
            return {
                "codes_flat": npz["codes_flat"],
                "phones_flat": npz["phones_flat"],
                "offsets": npz["offsets"],
                "utterance_ids": expected_utts,
                "speaker_ids": npz["speaker_ids"].tolist(),
                "codebook": npz["codebook"],
                "extraction_sec": 0.0,
                "from_cache": True,
            }

    codebook = model.quantizer.layers[0].codebook.embed.detach().to("cpu", dtype=torch.float64).numpy()

    t0 = time.perf_counter()
    codes_list: list[np.ndarray] = []
    phones_list: list[np.ndarray] = []
    offsets = [0]

    with torch.no_grad():
        for idx, row in enumerate(df_split.itertuples(index=False), start=1):
            wav_path = ROOT_DIR / row.wav_path
            audio_16k, sr = sf.read(wav_path, dtype="float32", always_2d=False)
            assert sr == 16000, f"Expected 16 kHz, got {sr}"
            audio_24k = resample_poly(audio_16k, 3, 2).astype(np.float32)

            inp = torch.from_numpy(audio_24k).unsqueeze(0).unsqueeze(0).to(device)
            encoded = model.encode(inp, bandwidth=1.5)
            # audio_codes shape: (n_chunks, batch=1, n_q=2, n_frames)
            rvq1 = encoded.audio_codes[:, 0, 0, :].reshape(-1).detach().to("cpu", dtype=torch.int32).numpy()

            phone_seq = map_phonemes_to_75hz_frames(
                events_by_utt[row.utterance_id],
                n_frames=len(rvq1),
                base_to_id=base_to_id,
            )
            codes_list.append(rvq1)
            phones_list.append(phone_seq)
            offsets.append(offsets[-1] + len(rvq1))
            if idx % 250 == 0 or idx == len(df_split):
                print(f"[EnCodec RVQ-1] {idx}/{len(df_split)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
    elapsed_sec = time.perf_counter() - t0

    codes_flat = np.concatenate(codes_list, axis=0).astype(np.int32)
    phones_flat = np.concatenate(phones_list, axis=0).astype(np.int32)
    offsets_arr = np.asarray(offsets, dtype=np.int64)

    if use_cache:
        np.savez(
            cache_file,
            utterance_ids=np.asarray(expected_utts, dtype=str),
            speaker_ids=np.asarray(df_split["speaker_id"].tolist(), dtype=str),
            offsets=offsets_arr,
            codes_flat=codes_flat,
            phones_flat=phones_flat,
            codebook=codebook,
        )

    return {
        "codes_flat": codes_flat,
        "phones_flat": phones_flat,
        "offsets": offsets_arr,
        "utterance_ids": expected_utts,
        "speaker_ids": df_split["speaker_id"].tolist(),
        "codebook": codebook,
        "extraction_sec": float(elapsed_sec),
        "from_cache": False,
    }


def run_smoke_test(n_utts: int = 10) -> dict[str, Any]:
    """Run a 10-utterance EnCodec RVQ-1 smoke & timing test."""
    device, device_name = get_active_device()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    events_by_utt, base_to_id = load_base_phone_events_and_vocab()

    test_spks = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])
    df_sample = df[df["speaker_id"].isin(test_spks)].head(n_utts).reset_index(drop=True)

    _, model = load_encodec(device)
    data = extract_rvq1_codes(
        df_split=df_sample,
        events_by_utt=events_by_utt,
        base_to_id=base_to_id,
        model=model,
        device=device,
        use_cache=False,
    )
    clear_device_cache(device)

    n_test_total = len(df[df["speaker_id"].isin(test_spks)])
    proj_sec = (data["extraction_sec"] / len(df_sample)) * n_test_total
    result = {
        "model": "facebook/encodec_24khz (RVQ-1)",
        "device": device,
        "device_name": device_name,
        "n_smoke_utts": len(df_sample),
        "smoke_frames_75hz": int(len(data["codes_flat"])),
        "codes_dtype": str(data["codes_flat"].dtype),
        "codebook_shape": list(data["codebook"].shape),
        "min_code": int(data["codes_flat"].min()),
        "max_code": int(data["codes_flat"].max()),
        "smoke_runtime_sec": round(data["extraction_sec"], 3),
        "projected_1584_utts_sec": round(proj_sec, 1),
    }
    print("ENCODEC_SMOKE:", json.dumps(result))
    return result


def run_full() -> dict[str, Any]:
    """Run full View B unseen_test EnCodec RVQ-1 evaluation."""
    t_total_0 = time.perf_counter()
    device, device_name = get_active_device()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    events_by_utt, base_to_id = load_base_phone_events_and_vocab()

    test_spks = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])
    df_test = df[df["speaker_id"].isin(test_spks)].sort_values("utterance_id").reset_index(drop=True)

    _, model = load_encodec(device)
    data = extract_rvq1_codes(
        df_split=df_test,
        events_by_utt=events_by_utt,
        base_to_id=base_to_id,
        model=model,
        device=device,
        use_cache=True,
    )
    del model
    clear_device_cache(device)

    offsets = data["offsets"]
    codes_flat = data["codes_flat"]
    phones_flat = data["phones_flat"]
    cluster_seqs = [codes_flat[int(offsets[i]) : int(offsets[i + 1])] for i in range(len(df_test))]
    phone_seqs = [phones_flat[int(offsets[i]) : int(offsets[i + 1])] for i in range(len(df_test))]

    stage1_report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=data["speaker_ids"],
        num_clusters=NUM_CLUSTERS,
        codebook_centroids=data["codebook"],
        frame_rate_hz=ENCODEC_FRAME_RATE_HZ,
        seed=SEED,
        n_probe_splits=5,
        max_abx_triplets=1000,
    )

    payload = {
        "model": "facebook/encodec_24khz",
        "quantizer_layer": "RVQ-1 (index 0)",
        "bandwidth": 1.5,
        "frame_rate_hz": ENCODEC_FRAME_RATE_HZ,
        "frame_center_formula": "t_i = (i + 0.5) / 75.0 seconds (i = 0..ceil(n_samples_24k / 320)-1)",
        "device": device,
        "device_name": device_name,
        "seed": SEED,
        "unseen_test_split": {
            "n_speakers": len(test_spks),
            "n_utterances": len(df_test),
            "n_frames": int(len(codes_flat)),
            "extraction_sec": round(data["extraction_sec"], 2),
            "from_cache": bool(data["from_cache"]),
        },
        "total_runtime_sec": round(time.perf_counter() - t_total_0, 2),
        "stage1_metrics": stage1_report,
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"ENCODEC_RVQ1 | "
        f"lin_spk={stage1_report['gate2_speaker_erasure']['linear_probe_accuracy']:.4f} | "
        f"mlp_spk={stage1_report['gate2_speaker_erasure']['mlp_probe_accuracy']:.4f} | "
        f"EER={stage1_report['gate2_speaker_erasure']['verification_eer_pct']:.2f}% | "
        f"PNMI={stage1_report['gate3_phonetic_grouping']['pnmi']:.4f} | "
        f"erank={stage1_report['gate4_codebook_health']['effective_rank']:.2f}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1A EnCodec 24 kHz RVQ-1 baseline")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-utterance smoke & timing test")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_full()


if __name__ == "__main__":
    main()
