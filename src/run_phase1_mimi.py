"""Phase 1B Baseline 4: Frozen Kyutai Mimi (Semantic Layer 1, 12.5 Hz, K=2048).

Resamples View B's 24 unseen_test speakers (1,584 utterances) from 16 kHz to
24 kHz via scipy.signal.resample_poly(audio, 3, 2), extracts Semantic Layer 1
(index 0) discrete codes on Intel Arc XPU (with CPU fallback), maps Phase 0's
phoneme intervals onto Mimi's 12.5 Hz (80 ms) frame-center grid, and evaluates
via src/eval_stage1.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, MimiModel

from eval_stage1 import evaluate_stage1
from phase1_common import (
    MANIFEST_PATH,
    METADATA_CSV_PATH,
    ROOT_DIR,
    SEED,
    clear_device_cache,
    get_active_device,
    load_base_phone_events_and_vocab,
    map_phonemes_to_frame_grid,
)

LOCAL_MIMI_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "models" / "mimi"
CACHE_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "mimi_l1"
RESULTS_JSON_PATH = ROOT_DIR / "outputs" / "phase1" / "mimi_l1_results.json"

MIMI_FRAME_RATE_HZ = 12.5
NUM_CLUSTERS = 2048


def load_mimi(device: str) -> tuple[AutoFeatureExtractor, MimiModel]:
    """Load frozen Kyutai Mimi feature extractor and model onto target device."""
    local_ok = (LOCAL_MIMI_DIR / "model.safetensors").exists()
    source = str(LOCAL_MIMI_DIR) if local_ok else "kyutai/mimi"
    feat_extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=local_ok)
    model = MimiModel.from_pretrained(source, local_files_only=local_ok)
    model.to(device)
    model.eval()
    return feat_extractor, model


def extract_mimi_l1_codes(
    df_split: pd.DataFrame,
    events_by_utt: dict[str, list[dict[str, Any]]],
    base_to_id: dict[str, int],
    model: MimiModel,
    device: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Extract Mimi Semantic Layer 1 codes and aligned 12.5 Hz phone IDs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "view_b_unseen_test_mimi_l1.npz"
    expected_utts = df_split["utterance_id"].tolist()

    if use_cache and cache_file.exists():
        npz = np.load(cache_file, allow_pickle=False)
        if npz["utterance_ids"].tolist() == expected_utts:
            cb = npz["codebook"] if "codebook" in npz.files else None
            return {
                "codes_flat": npz["codes_flat"],
                "phones_flat": npz["phones_flat"],
                "offsets": npz["offsets"],
                "utterance_ids": expected_utts,
                "speaker_ids": npz["speaker_ids"].tolist(),
                "codebook": cb,
                "extraction_sec": 0.0,
                "from_cache": True,
            }

    codebook: np.ndarray | None = None
    try:
        cb_tensor = model.quantizer.semantic_residual_vector_quantizer.layers[0].codebook.embed
        codebook = cb_tensor.detach().to("cpu", dtype=torch.float64).numpy()
    except AttributeError:
        codebook = None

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
            encoded = model.encode(inp, num_quantizers=1)
            # audio_codes shape: (batch=1, num_quantizers=1, n_frames)
            l1 = encoded.audio_codes[0, 0, :].detach().to("cpu", dtype=torch.int32).numpy()

            phone_seq = map_phonemes_to_frame_grid(
                events_by_utt[row.utterance_id],
                n_frames=len(l1),
                frame_rate_hz=MIMI_FRAME_RATE_HZ,
                base_to_id=base_to_id,
            )
            codes_list.append(l1)
            phones_list.append(phone_seq)
            offsets.append(offsets[-1] + len(l1))
            if idx % 250 == 0 or idx == len(df_split):
                print(f"[Mimi L1] {idx}/{len(df_split)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
    elapsed_sec = time.perf_counter() - t0

    codes_flat = np.concatenate(codes_list, axis=0).astype(np.int32)
    phones_flat = np.concatenate(phones_list, axis=0).astype(np.int32)
    offsets_arr = np.asarray(offsets, dtype=np.int64)

    if use_cache:
        save_kwargs: dict[str, Any] = {
            "utterance_ids": np.asarray(expected_utts, dtype=str),
            "speaker_ids": np.asarray(df_split["speaker_id"].tolist(), dtype=str),
            "offsets": offsets_arr,
            "codes_flat": codes_flat,
            "phones_flat": phones_flat,
        }
        if codebook is not None:
            save_kwargs["codebook"] = codebook
        np.savez(cache_file, **save_kwargs)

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
    """Run a 10-utterance Mimi L1 smoke & timing test."""
    device, device_name = get_active_device()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    events_by_utt, base_to_id = load_base_phone_events_and_vocab()

    test_spks = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])
    df_sample = df[df["speaker_id"].isin(test_spks)].head(n_utts).reset_index(drop=True)

    _, model = load_mimi(device)
    data = extract_mimi_l1_codes(
        df_split=df_sample,
        events_by_utt=events_by_utt,
        base_to_id=base_to_id,
        model=model,
        device=device,
        use_cache=False,
    )
    del model
    clear_device_cache(device)

    n_test_total = len(df[df["speaker_id"].isin(test_spks)])
    proj_sec = (data["extraction_sec"] / len(df_sample)) * n_test_total
    result = {
        "model": "kyutai/mimi (Semantic L1)",
        "device": device,
        "device_name": device_name,
        "n_smoke_utts": len(df_sample),
        "smoke_frames_12_5hz": int(len(data["codes_flat"])),
        "codes_dtype": str(data["codes_flat"].dtype),
        "codebook_shape": list(data["codebook"].shape) if data["codebook"] is not None else None,
        "min_code": int(data["codes_flat"].min()),
        "max_code": int(data["codes_flat"].max()),
        "smoke_runtime_sec": round(data["extraction_sec"], 3),
        "projected_1584_utts_sec": round(proj_sec, 1),
    }
    print("MIMI_SMOKE:", json.dumps(result))
    return result


def run_full() -> dict[str, Any]:
    """Run full View B unseen_test Mimi L1 evaluation."""
    t_total_0 = time.perf_counter()
    device, device_name = get_active_device()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    events_by_utt, base_to_id = load_base_phone_events_and_vocab()

    test_spks = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])
    df_test = df[df["speaker_id"].isin(test_spks)].sort_values("utterance_id").reset_index(drop=True)

    _, model = load_mimi(device)
    data = extract_mimi_l1_codes(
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
        frame_rate_hz=MIMI_FRAME_RATE_HZ,
        seed=SEED,
        n_probe_splits=5,
        max_abx_triplets=1000,
    )

    payload = {
        "model": "kyutai/mimi",
        "quantizer_layer": "Semantic L1 (index 0)",
        "frame_rate_hz": MIMI_FRAME_RATE_HZ,
        "frame_center_formula": "t_i = (i + 0.5) / 12.5 seconds (80 ms per frame)",
        "codebook_shape": list(data["codebook"].shape) if data["codebook"] is not None else None,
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
        f"MIMI_L1 | "
        f"lin_spk={stage1_report['gate2_speaker_erasure']['linear_probe_accuracy']:.4f} | "
        f"mlp_spk={stage1_report['gate2_speaker_erasure']['mlp_probe_accuracy']:.4f} | "
        f"EER={stage1_report['gate2_speaker_erasure']['verification_eer_pct']:.2f}% | "
        f"PNMI={stage1_report['gate3_phonetic_grouping']['pnmi']:.4f} | "
        f"erank={stage1_report['gate4_codebook_health']['effective_rank']}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1B Kyutai Mimi Semantic L1 baseline")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-utterance smoke & timing test")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_full()


if __name__ == "__main__":
    main()
