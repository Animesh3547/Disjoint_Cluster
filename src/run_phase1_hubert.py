"""Phase 1A Baseline 1: Frozen HuBERT-base (Layer 9) + Disjoint Hard k-means.

Fits MiniBatchKMeans (K in {100, 200, 500}, seed=42) strictly on View B's 16 fit
speakers (1,119 utterances) and evaluates strictly on View B's 24 unseen_test
speakers (1,584 utterances) through src/eval_stage1.py.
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
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoFeatureExtractor, HubertModel

from eval_stage1 import evaluate_stage1

ROOT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
METADATA_CSV_PATH = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_metadata.csv"
ALIGNMENT_NPZ_PATH = ROOT_DIR / "data" / "alignments" / "librispeech_dev_clean_50hz.npz"

LOCAL_HUBERT_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "models" / "hubert-base-ls960"
CACHE_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "hubert_l9"
RESULTS_JSON_PATH = ROOT_DIR / "outputs" / "phase1" / "hubert_l9_kmeans_results.json"

SEED = 42
K_VALUES = (100, 200, 500)
HUBERT_LAYER = 9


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


def load_hubert(device: str) -> tuple[AutoFeatureExtractor, HubertModel]:
    """Load frozen HuBERT-base feature extractor and model onto target device."""
    model_source = str(LOCAL_HUBERT_DIR) if (LOCAL_HUBERT_DIR / "pytorch_model.bin").exists() else "facebook/hubert-base-ls960"
    local_only = model_source == str(LOCAL_HUBERT_DIR)
    feat_extractor = AutoFeatureExtractor.from_pretrained(model_source, local_files_only=local_only)
    model = HubertModel.from_pretrained(
        model_source,
        output_hidden_states=True,
        local_files_only=local_only,
    )
    model.to(device)
    model.eval()
    return feat_extractor, model


def load_phase0_alignments() -> dict[str, np.ndarray]:
    """Load Phase 0 50 Hz base-phoneme arrays indexed by utterance_id."""
    npz = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    utt_ids = npz["utterance_ids"]
    offsets = npz["offsets"]
    base_flat = npz["base_phone_ids_flat"]
    return {
        str(utt_ids[i]): base_flat[int(offsets[i]) : int(offsets[i + 1])]
        for i in range(len(utt_ids))
    }


def extract_split_features(
    df_split: pd.DataFrame,
    phone_by_utt: dict[str, np.ndarray],
    feat_extractor: AutoFeatureExtractor,
    model: HubertModel,
    device: str,
    split_name: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Extract and cache HuBERT Layer-9 50 Hz embeddings for a split."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat_file = CACHE_DIR / f"{split_name}_frames_l9.npy"
    meta_file = CACHE_DIR / f"{split_name}_meta.npz"

    expected_utts = df_split["utterance_id"].tolist()
    if use_cache and feat_file.exists() and meta_file.exists():
        meta = np.load(meta_file, allow_pickle=False)
        if meta["utterance_ids"].tolist() == expected_utts:
            frames_mm = np.load(feat_file, mmap_mode="r")
            return {
                "frames": frames_mm,
                "offsets": meta["offsets"],
                "utterance_ids": meta["utterance_ids"].tolist(),
                "speaker_ids": meta["speaker_ids"].tolist(),
                "phones_flat": meta["phones_flat"],
                "mean_pooled": meta["mean_pooled"],
                "adjusted_frame_count_utts": int(meta["adjusted_frame_count_utts"]),
                "extraction_sec": 0.0,
                "from_cache": True,
            }

    t0 = time.perf_counter()
    utt_feats: list[np.ndarray] = []
    utt_mean_pooled: list[np.ndarray] = []
    utt_phones: list[np.ndarray] = []
    offsets = [0]
    adjusted_count = 0

    with torch.no_grad():
        for idx, row in enumerate(df_split.itertuples(index=False), start=1):
            wav_path = ROOT_DIR / row.wav_path
            audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
            assert sr == 16000, f"Expected 16 kHz, got {sr} for {wav_path}"

            inputs = feat_extractor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
                padding=False,
            )
            input_values = inputs["input_values"].to(device)
            outputs = model(input_values, output_hidden_states=True)
            l9 = outputs.hidden_states[HUBERT_LAYER].squeeze(0).detach().to("cpu", dtype=torch.float32).numpy()

            aligned_phones = phone_by_utt[row.utterance_id]
            if len(l9) != len(aligned_phones):
                adjusted_count += 1
                min_len = min(len(l9), len(aligned_phones))
                l9 = l9[:min_len]
                aligned_phones = aligned_phones[:min_len]

            utt_feats.append(l9)
            utt_mean_pooled.append(l9.mean(axis=0))
            utt_phones.append(aligned_phones.astype(np.int32))
            offsets.append(offsets[-1] + len(l9))
            if idx % 250 == 0 or idx == len(df_split):
                print(f"[HuBERT {split_name}] {idx}/{len(df_split)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
    elapsed_sec = time.perf_counter() - t0

    frames_arr = np.concatenate(utt_feats, axis=0).astype(np.float32)
    phones_flat = np.concatenate(utt_phones, axis=0).astype(np.int32)
    mean_pooled = np.stack(utt_mean_pooled, axis=0).astype(np.float32)
    offsets_arr = np.asarray(offsets, dtype=np.int64)

    if use_cache:
        np.save(feat_file, frames_arr)
        np.savez(
            meta_file,
            utterance_ids=np.asarray(expected_utts, dtype=str),
            speaker_ids=np.asarray(df_split["speaker_id"].tolist(), dtype=str),
            offsets=offsets_arr,
            phones_flat=phones_flat,
            mean_pooled=mean_pooled,
            adjusted_frame_count_utts=np.asarray(adjusted_count, dtype=np.int32),
        )

    return {
        "frames": frames_arr,
        "offsets": offsets_arr,
        "utterance_ids": expected_utts,
        "speaker_ids": df_split["speaker_id"].tolist(),
        "phones_flat": phones_flat,
        "mean_pooled": mean_pooled,
        "adjusted_frame_count_utts": adjusted_count,
        "extraction_sec": float(elapsed_sec),
        "from_cache": False,
    }


def predict_clusters_chunked(
    kmeans: MiniBatchKMeans,
    frames: np.ndarray,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Assign each frame to its single nearest centroid without excessive RAM usage."""
    n = len(frames)
    preds = np.empty(n, dtype=np.int32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        preds[start:end] = kmeans.predict(np.asarray(frames[start:end], dtype=np.float32))
    return preds


def run_smoke_test(n_utts: int = 10) -> dict[str, Any]:
    """Run a 10-utterance smoke test verifying tensor shapes, alignment, and projected runtime."""
    device, device_name = get_active_device()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    phone_by_utt = load_phase0_alignments()

    view_b = manifest["views"]["local_kmeans_disjoint_16_24"]
    fit_spks = set(view_b["fit"]["speaker_ids"])
    test_spks = set(view_b["unseen_test"]["speaker_ids"])

    df_sample = pd.concat([
        df[df["speaker_id"].isin(fit_spks)].head(n_utts // 2),
        df[df["speaker_id"].isin(test_spks)].head(n_utts - n_utts // 2),
    ], ignore_index=True)

    feat_extractor, model = load_hubert(device)
    data = extract_split_features(
        df_split=df_sample,
        phone_by_utt=phone_by_utt,
        feat_extractor=feat_extractor,
        model=model,
        device=device,
        split_name="smoke",
        use_cache=False,
    )
    clear_device_cache(device)

    total_utts = len(df)
    proj_sec = (data["extraction_sec"] / len(df_sample)) * total_utts
    result = {
        "model": "facebook/hubert-base-ls960 (Layer 9)",
        "device": device,
        "device_name": device_name,
        "n_smoke_utts": len(df_sample),
        "smoke_frames": int(len(data["frames"])),
        "feature_dim": int(data["frames"].shape[1]),
        "dtype": str(data["frames"].dtype),
        "adjusted_frame_count_utts": int(data["adjusted_frame_count_utts"]),
        "smoke_runtime_sec": round(data["extraction_sec"], 3),
        "projected_2703_utts_sec": round(proj_sec, 1),
    }
    print("HUBERT_SMOKE:", json.dumps(result))
    return result


def run_full() -> dict[str, Any]:
    """Run full View B HuBERT-L9 extraction + k-means sweep (K=100, 200, 500)."""
    t_total_0 = time.perf_counter()
    device, device_name = get_active_device()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    phone_by_utt = load_phase0_alignments()

    view_b = manifest["views"]["local_kmeans_disjoint_16_24"]
    fit_spks = set(view_b["fit"]["speaker_ids"])
    test_spks = set(view_b["unseen_test"]["speaker_ids"])
    assert fit_spks.isdisjoint(test_spks), "Speaker leakage in View B"

    df_fit = df[df["speaker_id"].isin(fit_spks)].sort_values("utterance_id").reset_index(drop=True)
    df_test = df[df["speaker_id"].isin(test_spks)].sort_values("utterance_id").reset_index(drop=True)

    feat_extractor, model = load_hubert(device)
    fit_data = extract_split_features(
        df_split=df_fit,
        phone_by_utt=phone_by_utt,
        feat_extractor=feat_extractor,
        model=model,
        device=device,
        split_name="view_b_fit",
        use_cache=True,
    )
    test_data = extract_split_features(
        df_split=df_test,
        phone_by_utt=phone_by_utt,
        feat_extractor=feat_extractor,
        model=model,
        device=device,
        split_name="view_b_unseen_test",
        use_cache=True,
    )
    del model
    clear_device_cache(device)

    fit_frames = np.asarray(fit_data["frames"], dtype=np.float32)
    test_frames = np.asarray(test_data["frames"], dtype=np.float32)
    test_offsets = test_data["offsets"]
    test_phones_flat = test_data["phones_flat"]
    test_speaker_ids = test_data["speaker_ids"]

    phone_seqs = [
        test_phones_flat[int(test_offsets[i]) : int(test_offsets[i + 1])]
        for i in range(len(df_test))
    ]

    kmeans_hyperparams = {
        "algorithm": "MiniBatchKMeans",
        "l2_normalized": False,
        "batch_size": 4096,
        "max_iter": 100,
        "n_init": 3,
        "random_state": SEED,
    }

    results_by_k: dict[str, Any] = {}
    for k in K_VALUES:
        tk0 = time.perf_counter()
        km = MiniBatchKMeans(
            n_clusters=k,
            batch_size=4096,
            max_iter=100,
            n_init=3,
            random_state=SEED,
        )
        km.fit(fit_frames)
        centroids = km.cluster_centers_.astype(np.float64)
        test_preds_flat = predict_clusters_chunked(km, test_frames)
        np.save(CACHE_DIR / f"view_b_unseen_test_k{k}_ids.npy", test_preds_flat)

        cluster_seqs = [
            test_preds_flat[int(test_offsets[i]) : int(test_offsets[i + 1])]
            for i in range(len(df_test))
        ]
        stage1_report = evaluate_stage1(
            cluster_sequences=cluster_seqs,
            phone_sequences=phone_seqs,
            speaker_ids=test_speaker_ids,
            num_clusters=k,
            codebook_centroids=centroids,
            frame_rate_hz=50.0,
            seed=SEED,
            n_probe_splits=5,
            max_abx_triplets=1000,
        )
        results_by_k[str(k)] = {
            "k": int(k),
            "kmeans_fit_eval_sec": round(time.perf_counter() - tk0, 2),
            "stage1_metrics": stage1_report,
        }
        print(
            f"HUBERT_L9 K={k} | "
            f"lin_spk={stage1_report['gate2_speaker_erasure']['linear_probe_accuracy']:.4f} | "
            f"mlp_spk={stage1_report['gate2_speaker_erasure']['mlp_probe_accuracy']:.4f} | "
            f"EER={stage1_report['gate2_speaker_erasure']['verification_eer_pct']:.2f}% | "
            f"PNMI={stage1_report['gate3_phonetic_grouping']['pnmi']:.4f} | "
            f"erank={stage1_report['gate4_codebook_health']['effective_rank']:.2f}"
        )

    payload = {
        "model": "facebook/hubert-base-ls960",
        "layer": HUBERT_LAYER,
        "frame_rate_hz": 50.0,
        "device": device,
        "device_name": device_name,
        "seed": SEED,
        "kmeans_hyperparams": kmeans_hyperparams,
        "fit_split": {
            "n_speakers": len(fit_spks),
            "n_utterances": len(df_fit),
            "n_frames": int(len(fit_frames)),
            "adjusted_frame_count_utts": int(fit_data["adjusted_frame_count_utts"]),
            "extraction_sec": round(fit_data["extraction_sec"], 2),
            "from_cache": bool(fit_data["from_cache"]),
        },
        "unseen_test_split": {
            "n_speakers": len(test_spks),
            "n_utterances": len(df_test),
            "n_frames": int(len(test_frames)),
            "adjusted_frame_count_utts": int(test_data["adjusted_frame_count_utts"]),
            "extraction_sec": round(test_data["extraction_sec"], 2),
            "from_cache": bool(test_data["from_cache"]),
        },
        "total_runtime_sec": round(time.perf_counter() - t_total_0, 2),
        "results_by_k": results_by_k,
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1A HuBERT-L9 + k-means baseline")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-utterance smoke & timing test")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_full()


if __name__ == "__main__":
    main()
