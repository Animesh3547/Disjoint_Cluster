"""Phase 2B Safeguarded Cloud Trainer: DC-Spin + Temporal Smoothness + Voicing-Safe Perturbation.

Supports:
  - Google Colab (1x T4, fp16 backbone + fp32 clustering/Sinkhorn)
  - Kaggle (T4 x2, DataParallel + fp16 backbone + fp32 clustering/Sinkhorn)
  - Local Intel Arc 130T (xpu) / CPU for fast smoke tests

Enforces 3-way speaker disjointness (train / held-out val / dev-clean test),
fail-fast NaN/Inf poisoning guard, validation early-stopping & overfit watchdog,
and lightweight trainable-only checkpoints (~58-60 MB).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import HubertModel

from training_guards import (
    NaNInfGuard,
    TrainingHealthMonitor,
    assert_three_way_speaker_disjoint,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT_DIR / "configs" / "phase0_split_manifest.json"
METADATA_CSV_PATH = ROOT_DIR / "data" / "processed" / "librispeech_dev_clean_metadata.csv"
LOCAL_HUBERT_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "models" / "hubert-base-ls960"
HF_LIBRISPEECH_REPO = "openslr/librispeech_asr"

SAMPLE_RATE = 16000
CROP_SAMPLES = 64000  # 4.0 seconds fixed window at 16 kHz
SEED = 42


def set_all_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def resolve_device() -> tuple[str, str]:
    """Select best available accelerator: CUDA -> XPU -> CPU."""
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(n)]
        return "cuda", f"{n}x {names[0]}"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", str(torch.xpu.get_device_name(0))
    return "cpu", "CPU"


def assert_no_speaker_overlap(
    train_speaker_ids: set[str] | list[str],
    forbidden_speaker_ids: set[str] | list[str],
) -> None:
    """Enforce zero speaker leakage between training and forbidden speaker sets."""
    assert_three_way_speaker_disjoint(train_speaker_ids, [], forbidden_speaker_ids)


def load_dev_clean_speaker_ids() -> set[str]:
    """Load all 40 LibriSpeech dev-clean speaker IDs from Phase 0 manifest."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {str(s) for s in manifest["views"]["pretrained_unseen_40"]["unseen_test"]["speaker_ids"]}


def perturb_waveform_voicing_safe(
    wav_np: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    hop_length: int = 128,
    alpha_override: float | None = None,
) -> np.ndarray:
    """Voicing-safe STFT VTLP + upper-band EQ preserving < 350 Hz fundamental energy."""
    orig_len = len(wav_np)
    wav_t = torch.from_numpy(wav_np.astype(np.float32))
    window = torch.hann_window(n_fft)
    stft = torch.stft(wav_t, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
    mag = torch.abs(stft)
    phase = torch.angle(stft)

    n_freq, n_time = mag.shape
    nyquist = sample_rate / 2.0
    freqs_hz = torch.linspace(0.0, nyquist, n_freq)

    f_low = 350.0
    f_high = 7500.0
    alpha = float(alpha_override) if alpha_override is not None else float(rng.uniform(0.85, 1.15))

    u = torch.clamp((freqs_hz - f_low) / (f_high - f_low), 0.0, 1.0)
    u_hi = 0.85
    u_anchor = u_hi * min(alpha, 1.0)
    u_warped = torch.where(
        u <= u_anchor,
        u / alpha,
        (u - u_anchor) * ((1.0 - u_anchor / alpha) / max(1e-4, 1.0 - u_anchor)) + (u_anchor / alpha),
    )
    u_warped = torch.clamp(u_warped, 0.0, 1.0)
    warped_hz = torch.where(
        freqs_hz <= f_low,
        freqs_hz,
        torch.where(freqs_hz >= f_high, freqs_hz, f_low + u_warped * (f_high - f_low)),
    )

    y_grid = ((warped_hz / nyquist) * 2.0 - 1.0)[:, None].expand(n_freq, n_time)
    x_grid = torch.linspace(-1.0, 1.0, n_time)[None, :].expand(n_freq, n_time)
    grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(0)

    mag_warped = F.grid_sample(
        mag.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).squeeze(0).squeeze(0)

    eq_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    eq_amp_db = float(rng.uniform(0.0, 3.0))
    tilt_db = float(rng.uniform(-3.0, 3.0))
    taper = torch.where((freqs_hz > f_low) & (freqs_hz < f_high), torch.sin(math.pi * u), torch.zeros_like(u))
    gain_db = taper * (tilt_db * (u - 0.5) + eq_amp_db * torch.sin(2.0 * math.pi * 2.0 * u + eq_phase))
    gain = torch.pow(10.0, gain_db / 20.0)[:, None]

    low_mask = freqs_hz < f_low
    mag_final = torch.where(low_mask[:, None], mag, mag_warped * gain)

    spec_pert = mag_final * torch.exp(1j * phase)
    wav_pert = torch.istft(spec_pert, n_fft=n_fft, hop_length=hop_length, window=window, length=orig_len)
    return wav_pert.numpy().astype(np.float32)


def _normalize_tensor_wav(wav: np.ndarray) -> np.ndarray:
    mean = float(wav.mean())
    std = float(wav.std())
    return ((wav - mean) / max(std, 1e-5)).astype(np.float32)


class FixedCropSpinDataset(Dataset):
    """Fixed 4.0 s crop dataset yielding (norm_orig, norm_pert) pairs."""

    def __init__(
        self,
        wav_paths: list[Path],
        crop_samples: int = CROP_SAMPLES,
        seed: int = SEED,
        deterministic_eval: bool = False,
    ) -> None:
        self.wav_paths = wav_paths
        self.crop_samples = crop_samples
        self.seed = seed
        self.deterministic_eval = deterministic_eval

    def __len__(self) -> int:
        return len(self.wav_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seed_offset = idx * 7919 if self.deterministic_eval else (idx * 7919 + int(torch.initial_seed() % 100000))
        rng = np.random.default_rng(self.seed + seed_offset)
        wav, sr = sf.read(self.wav_paths[idx], dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        assert sr == SAMPLE_RATE, f"Expected 16 kHz audio, got {sr} for {self.wav_paths[idx]}"

        if len(wav) >= self.crop_samples:
            if self.deterministic_eval or len(wav) == self.crop_samples:
                start = max(0, (len(wav) - self.crop_samples) // 2)
            else:
                start = int(rng.integers(0, len(wav) - self.crop_samples + 1))
            crop = wav[start : start + self.crop_samples]
        else:
            pad_len = self.crop_samples - len(wav)
            crop = np.pad(wav, (0, pad_len), mode="constant")

        crop_pert = perturb_waveform_voicing_safe(crop, rng)
        return (
            torch.from_numpy(_normalize_tensor_wav(crop)),
            torch.from_numpy(_normalize_tensor_wav(crop_pert)),
        )


def _infer_speaker_id_from_audio_path(path: Path) -> str:
    """Infer LibriSpeech speaker_id from either <spk>/<chap>/<utt>.flac or flat <spk>-<chap>-<utt>.flac."""
    stem_parts = path.stem.split("-")
    if len(stem_parts) >= 3 and stem_parts[0].isdigit():
        return stem_parts[0]
    return path.parts[-3]


def _unpack_parquet_shards_to_wavs(
    parquet_paths: list[Path],
    cache_audio_dir: Path,
) -> list[tuple[Path, str]]:
    """Decode embedded FLAC/WAV bytes via soundfile.read(io.BytesIO(...)) into 16 kHz WAVs."""
    manifest_file = cache_audio_dir / "_unpacked_manifest.json"
    if manifest_file.exists():
        cached = json.loads(manifest_file.read_text(encoding="utf-8"))
        if cached.get("shards") == [p.name for p in parquet_paths]:
            entries = [(Path(item["path"]), str(item["speaker_id"])) for item in cached["items"]]
            if entries and all(p.exists() for p, _ in entries[:5]):
                print(f"[Data] Reusing {len(entries)} unpacked utterances from {cache_audio_dir}", flush=True)
                return entries

    cache_audio_dir.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[Path, str]] = []
    for s_idx, pq_path in enumerate(parquet_paths, start=1):
        print(f"[Data] Reading & decoding shard {s_idx}/{len(parquet_paths)}: {pq_path.name}", flush=True)
        pf = pq.ParquetFile(pq_path)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=["id", "speaker_id", "audio"])
            for row in table.to_pylist():
                utt_id = str(row["id"])
                spk_id = str(row["speaker_id"])
                audio_bytes = (row.get("audio") or {}).get("bytes")
                if not audio_bytes:
                    continue
                samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
                if samples.ndim == 2:
                    samples = samples.mean(axis=1)
                if sr != SAMPLE_RATE:
                    continue
                out_wav = cache_audio_dir / spk_id / f"{utt_id}.wav"
                if not out_wav.exists():
                    out_wav.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(out_wav, samples, sr, subtype="PCM_16")
                entries.append((out_wav, spk_id))

    manifest_file.write_text(
        json.dumps(
            {
                "shards": [p.name for p in parquet_paths],
                "items": [{"path": str(p), "speaker_id": s} for p, s in entries],
            }
        ),
        encoding="utf-8",
    )
    print(f"[Data] Unpacked {len(entries)} utterances into {cache_audio_dir}", flush=True)
    return entries


def ensure_librispeech100_splits(
    data_root: Path,
    n_val_speakers: int = 15,
    seed: int = SEED,
    max_shards: int = 0,
) -> tuple[list[Path], list[Path], set[str], set[str]]:
    """Load local/Kaggle train-clean-100 audio or fetch HF openslr/librispeech_asr parquet shards."""
    data_root = Path(data_root)

    # 1. Check pre-mounted local / Kaggle input directory for existing .flac/.wav files
    audio_files: list[Path] = []
    if data_root.exists():
        extracted_cache = data_root / "hf_unpacked_wavs"
        search_root = data_root / "LibriSpeech" / "train-clean-100"
        if search_root.exists():
            audio_files = sorted(list(search_root.rglob("*.flac")) + list(search_root.rglob("*.wav")))
        elif not extracted_cache.exists():
            audio_files = sorted(list(data_root.rglob("*.flac")) + list(data_root.rglob("*.wav")))

    if audio_files:
        print(f"[Data] Found {len(audio_files)} local audio files under {data_root} (0 download)", flush=True)
        entries = [(p, _infer_speaker_id_from_audio_path(p)) for p in audio_files]
    else:
        # 2. Check existing local parquet shards or download from openslr/librispeech_asr
        local_parquets = sorted((data_root / "clean" / "train.100").glob("*.parquet"))
        if not local_parquets and data_root.exists():
            local_parquets = sorted(data_root.rglob("*.parquet"))
        if local_parquets:
            if max_shards > 0:
                local_parquets = local_parquets[:max_shards]
            parquet_paths = local_parquets
            print(f"[Data] Using {len(parquet_paths)} cached parquet shard(s) under {data_root}", flush=True)
        else:
            from huggingface_hub import hf_hub_download, list_repo_files

            print(f"[Data] Listing clean/train.100 shards in HF {HF_LIBRISPEECH_REPO} ...", flush=True)
            all_shards = sorted(
                f
                for f in list_repo_files(HF_LIBRISPEECH_REPO, repo_type="dataset")
                if f.startswith("clean/train.100/") and f.endswith(".parquet")
            )
            if not all_shards:
                raise FileNotFoundError(f"No clean/train.100/*.parquet shards found in {HF_LIBRISPEECH_REPO}")
            target_shards = all_shards[:max_shards] if max_shards > 0 else all_shards
            data_root.mkdir(parents=True, exist_ok=True)
            parquet_paths = []
            for idx, shard_name in enumerate(target_shards, start=1):
                print(f"[Data] Downloading HF shard {idx}/{len(target_shards)}: {shard_name}", flush=True)
                local_p = hf_hub_download(
                    repo_id=HF_LIBRISPEECH_REPO,
                    filename=shard_name,
                    repo_type="dataset",
                    local_dir=str(data_root),
                )
                parquet_paths.append(Path(local_p))

        entries = _unpack_parquet_shards_to_wavs(parquet_paths, data_root / "hf_unpacked_wavs")

    if not entries:
        raise FileNotFoundError(f"No usable LibriSpeech train-clean-100 utterances found in {data_root}")

    speakers = sorted({spk for _, spk in entries})
    val_count = n_val_speakers if len(speakers) >= (n_val_speakers + 5) else max(1, len(speakers) // 4)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(speakers))
    val_spks = {speakers[int(i)] for i in perm[:val_count]}
    train_spks = {speakers[int(i)] for i in perm[val_count:]}

    dev_clean_spks = load_dev_clean_speaker_ids()
    assert_three_way_speaker_disjoint(train_spks, val_spks, dev_clean_spks)

    train_paths = [p for p, spk in entries if spk in train_spks]
    val_paths = [p for p, spk in entries if spk in val_spks]
    print(
        f"[Data] 3-way disjoint split verified: {len(train_spks)} train spks ({len(train_paths)} utts), "
        f"{len(val_spks)} val spks ({len(val_paths)} utts), 0 overlap with {len(dev_clean_spks)} dev-clean spks",
        flush=True,
    )
    return train_paths, val_paths, train_spks, val_spks


def load_local_view_b_splits(seed: int = SEED) -> tuple[list[Path], list[Path], set[str], set[str]]:
    """Split View B's 16 fit speakers into 12 train / 4 val, disjoint from 24 unseen_test."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    view_b = manifest["views"]["local_kmeans_disjoint_16_24"]
    fit_spks = sorted(str(s) for s in view_b["fit"]["speaker_ids"])
    dev_clean_spks = load_dev_clean_speaker_ids()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(fit_spks))
    val_spks = {fit_spks[int(i)] for i in perm[:4]}
    train_spks = {fit_spks[int(i)] for i in perm[4:]}

    # Note: fit_spks are part of dev-clean overall, so we assert disjointness against View B's 24 unseen test speakers
    view_b_unseen = {str(s) for s in view_b["unseen_test"]["speaker_ids"]}
    assert_three_way_speaker_disjoint(train_spks, val_spks, view_b_unseen)
    assert len(dev_clean_spks) == 40

    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    train_df = df[df["speaker_id"].isin(train_spks)].sort_values("utterance_id")
    val_df = df[df["speaker_id"].isin(val_spks)].sort_values("utterance_id")
    return (
        [ROOT_DIR / p for p in train_df["wav_path"].tolist()],
        [ROOT_DIR / p for p in val_df["wav_path"].tolist()],
        train_spks,
        val_spks,
    )


class SpinDCModel(nn.Module):
    """HuBERT-base (frozen CNN + L0-9) + Trainable L10-11 + 256-D Head + DC-Spin Codebooks."""

    def __init__(
        self,
        num_clusters: int = 200,
        aux_clusters: int = 2048,
        proj_dim: int = 256,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_clusters = int(num_clusters)
        self.aux_clusters = int(aux_clusters)
        self.proj_dim = int(proj_dim)
        self.temperature = float(temperature)

        local_ok = (LOCAL_HUBERT_DIR / "pytorch_model.bin").exists()
        source = str(LOCAL_HUBERT_DIR) if local_ok else "facebook/hubert-base-ls960"
        attn_impl = "sdpa" if torch.cuda.is_available() else "eager"
        self.hubert = HubertModel.from_pretrained(
            source,
            local_files_only=local_ok,
            attn_implementation=attn_impl,
        )
        self.hubert.config.mask_time_prob = 0.0
        self.hubert.config.mask_feature_prob = 0.0
        self.hubert.config.layerdrop = 0.0

        for p in self.hubert.parameters():
            p.requires_grad = False
        for layer_idx in (10, 11):
            for p in self.hubert.encoder.layers[layer_idx].parameters():
                p.requires_grad = True

        self.proj_head = nn.Sequential(
            nn.Linear(768, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_clusters, proj_dim), dim=-1))
        if aux_clusters > 0:
            self.aux_prototypes = nn.Parameter(F.normalize(torch.randn(aux_clusters, proj_dim), dim=-1))
        else:
            self.register_parameter("aux_prototypes", None)

    def train(self, mode: bool = True) -> "SpinDCModel":
        super().train(mode)
        self.hubert.feature_extractor.eval()
        self.hubert.feature_projection.eval()
        self.hubert.encoder.pos_conv_embed.eval()
        self.hubert.encoder.layer_norm.eval()
        for idx in range(10):
            self.hubert.encoder.layers[idx].eval()
        return self

    def forward(self, input_values: torch.Tensor) -> dict[str, torch.Tensor | None]:
        out = self.hubert(input_values)
        hid = out.last_hidden_state

        # Keep L2 normalization and cosine logits strictly in fp32 even inside CUDA fp16 autocast
        fp32_ctx = torch.amp.autocast("cuda", enabled=False) if torch.cuda.is_available() else contextlib.nullcontext()
        with fp32_ctx:
            hid_f32 = hid.float()
            z = F.normalize(self.proj_head(hid_f32), dim=-1)
            proto_norm = F.normalize(self.prototypes.float(), dim=-1)
            logits_main = torch.matmul(z, proto_norm.t()) / self.temperature

            logits_aux: torch.Tensor | None = None
            if self.aux_prototypes is not None:
                aux_norm = F.normalize(self.aux_prototypes.float(), dim=-1)
                logits_aux = torch.matmul(z, aux_norm.t()) / self.temperature

        return {"z": z, "logits_main": logits_main, "logits_aux": logits_aux}


def get_sinkhorn_gamma(
    step: int,
    gamma_start: float,
    gamma_end: float,
    warmup_steps: int = 0,
    decay_steps: int = 0,
) -> float:
    """Stateless exponential decay schedule for primary Sinkhorn gamma (1-indexed step)."""
    if decay_steps == 0 or gamma_start == gamma_end:
        return float(gamma_end)
    if step <= warmup_steps:
        return float(gamma_start)
    if step < warmup_steps + decay_steps:
        t = (step - warmup_steps) / float(decay_steps)
        return float(gamma_start * ((gamma_end / gamma_start) ** t))
    return float(gamma_end)


def resolve_and_validate_sinkhorn_schedule(
    args: argparse.Namespace,
    *,
    emit_warning: bool = True,
) -> dict[str, Any]:
    """Validate CLI Sinkhorn gamma schedule arguments and return normalized dict."""
    gamma_end = float(args.sinkhorn_gamma)
    gamma_start = gamma_end if args.sinkhorn_gamma_start is None else float(args.sinkhorn_gamma_start)
    warmup_steps = int(args.sinkhorn_gamma_warmup)
    decay_steps = int(args.sinkhorn_gamma_decay_steps)

    if not math.isfinite(gamma_end) or not (0.0 < gamma_end <= 1.0):
        raise ValueError(f"--sinkhorn-gamma must satisfy 0 < value <= 1.0, got {gamma_end}")
    if not math.isfinite(gamma_start) or not (0.0 < gamma_start <= 1.0):
        raise ValueError(f"--sinkhorn-gamma-start must satisfy 0 < value <= 1.0, got {gamma_start}")
    if warmup_steps < 0:
        raise ValueError(f"--sinkhorn-gamma-warmup must be >= 0, got {warmup_steps}")
    if decay_steps < 0:
        raise ValueError(f"--sinkhorn-gamma-decay-steps must be >= 0, got {decay_steps}")
    if gamma_start < gamma_end:
        raise ValueError(
            f"--sinkhorn-gamma-start ({gamma_start}) must be >= --sinkhorn-gamma ({gamma_end}) "
            "(downward relaxation only)."
        )
    if emit_warning and warmup_steps + decay_steps > int(args.max_steps):
        print(
            f"[Warning] sinkhorn warmup ({warmup_steps}) + decay_steps ({decay_steps}) = "
            f"{warmup_steps + decay_steps} > max_steps ({args.max_steps}); "
            "run will finish before reaching the flat gamma tail.",
            flush=True,
        )

    is_exp = (decay_steps > 0) and (gamma_start > gamma_end)
    return {
        "gamma_start": gamma_start,
        "gamma_end": gamma_end,
        "warmup_steps": warmup_steps,
        "decay_steps": decay_steps,
        "curve": "exp" if is_exp else "constant",
    }


def infer_checkpoint_sinkhorn_schedule(ckpt: dict[str, Any]) -> dict[str, Any]:
    """Extract checkpoint sinkhorn_schedule dict, inferring constant for legacy runs."""
    saved = ckpt.get("sinkhorn_schedule")
    if isinstance(saved, dict):
        return {
            "gamma_start": float(saved["gamma_start"]),
            "gamma_end": float(saved["gamma_end"]),
            "warmup_steps": int(saved["warmup_steps"]),
            "decay_steps": int(saved["decay_steps"]),
            "curve": str(saved["curve"]),
        }
    cfg = ckpt.get("config") or {}
    legacy_gamma = float(cfg.get("sinkhorn_gamma", ckpt.get("sinkhorn_gamma", 1.0)))
    return {
        "gamma_start": legacy_gamma,
        "gamma_end": legacy_gamma,
        "warmup_steps": 0,
        "decay_steps": 0,
        "curve": "constant",
    }


def validate_resume_sinkhorn_schedule(ckpt: dict[str, Any], expected: dict[str, Any]) -> None:
    """Raise ValueError when resumed checkpoint Sinkhorn schedule differs from CLI."""
    saved = infer_checkpoint_sinkhorn_schedule(ckpt)
    mismatch = (
        saved["curve"] != expected["curve"]
        or saved["warmup_steps"] != expected["warmup_steps"]
        or saved["decay_steps"] != expected["decay_steps"]
        or not math.isclose(saved["gamma_start"], expected["gamma_start"], rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(saved["gamma_end"], expected["gamma_end"], rel_tol=0.0, abs_tol=1e-9)
    )
    if mismatch:
        raise ValueError(
            "Sinkhorn schedule mismatch on --resume!\n"
            f"  checkpoint schedule: {saved}\n"
            f"  CLI schedule:        {expected}\n"
            "Use a fresh --output-dir or drop --resume to start a new run."
        )


def _capture_rng_state() -> dict[str, Any]:
    """Capture weights_only-safe RNG states for Python, NumPy, Torch, and active GPU."""
    np_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": [str(np_state[0]), np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])],
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            state["xpu"] = torch.xpu.get_rng_state_all()
        except Exception:
            pass
    return state


def _restore_rng_state(rng_state: dict[str, Any] | None) -> None:
    """Restore RNG states captured by _capture_rng_state()."""
    if not isinstance(rng_state, dict):
        return
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        alg, keys, pos, has_gauss, cached = rng_state["numpy"]
        np.random.set_state((str(alg), np.asarray(keys, dtype=np.uint32), int(pos), int(has_gauss), float(cached)))
    if "torch" in rng_state:
        torch.set_rng_state(rng_state["torch"])
    if "cuda" in rng_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["cuda"])
    if "xpu" in rng_state and hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            torch.xpu.set_rng_state_all(rng_state["xpu"])
        except Exception:
            pass


def compute_active_norm_perplexity(val_norm_perplexity: float, val_active_util: float) -> float:
    """Compute normalized perplexity over active clusters only (util as fraction 0..1)."""
    if val_active_util <= 0.0:
        return 0.0
    return float(val_norm_perplexity / val_active_util)


@torch.no_grad()
def sinkhorn_knopp_log(
    logits: torch.Tensor,
    temperature: float,
    eps: float = 0.08,
    n_iters: int = 3,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Unbalanced (KL-relaxed) log-space Sinkhorn-Knopp assignment strictly in fp32."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma}")
    fp32_ctx = torch.amp.autocast("cuda", enabled=False) if torch.cuda.is_available() else contextlib.nullcontext()
    with fp32_ctx:
        L = (logits.detach().float() * temperature) / eps
        L = L - torch.amax(L, dim=-1, keepdim=True)
        n_tokens, k_clusters = L.shape
        log_n = math.log(n_tokens)
        log_k = math.log(k_clusters)
        f = torch.zeros((1, k_clusters), device=L.device, dtype=torch.float32)
        for _ in range(n_iters):
            g = -torch.logsumexp(L + f, dim=1, keepdim=True)
            f = gamma * ((log_n - log_k) - torch.logsumexp(L + g, dim=0, keepdim=True))
        g = -torch.logsumexp(L + f, dim=1, keepdim=True)
        return torch.exp(L + f + g)


def compute_dc_spin_loss(
    out_a: dict[str, torch.Tensor | None],
    out_b: dict[str, torch.Tensor | None],
    temperature: float = 0.1,
    sinkhorn_eps: float = 0.08,
    sinkhorn_iters: int = 3,
    sinkhorn_gamma: float = 1.0,
    temporal_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float], np.ndarray]:
    """Compute primary + auxiliary swapped clustering losses and temporal smoothness in fp32."""
    fp32_ctx = torch.amp.autocast("cuda", enabled=False) if torch.cuda.is_available() else contextlib.nullcontext()
    with fp32_ctx:
        la = out_a["logits_main"].float()
        lb = out_b["logits_main"].float()
        flat_la = la.reshape(-1, la.shape[-1])
        flat_lb = lb.reshape(-1, lb.shape[-1])
        qa = sinkhorn_knopp_log(
            flat_la, temperature=temperature, eps=sinkhorn_eps, n_iters=sinkhorn_iters, gamma=sinkhorn_gamma
        )
        qb = sinkhorn_knopp_log(
            flat_lb, temperature=temperature, eps=sinkhorn_eps, n_iters=sinkhorn_iters, gamma=sinkhorn_gamma
        )
        loss_main = 0.5 * (
            -(qb * F.log_softmax(flat_la, dim=-1)).sum(dim=-1).mean()
            - (qa * F.log_softmax(flat_lb, dim=-1)).sum(dim=-1).mean()
        )

        loss_aux = torch.zeros((), device=la.device, dtype=torch.float32)
        if out_a["logits_aux"] is not None and out_b["logits_aux"] is not None:
            axa = out_a["logits_aux"].float()
            axb = out_b["logits_aux"].float()
            f_axa = axa.reshape(-1, axa.shape[-1])
            f_axb = axb.reshape(-1, axb.shape[-1])
            q_axa = sinkhorn_knopp_log(
                f_axa, temperature=temperature, eps=sinkhorn_eps, n_iters=sinkhorn_iters, gamma=1.0
            )
            q_axb = sinkhorn_knopp_log(
                f_axb, temperature=temperature, eps=sinkhorn_eps, n_iters=sinkhorn_iters, gamma=1.0
            )
            loss_aux = 0.5 * (
                -(q_axb * F.log_softmax(f_axa, dim=-1)).sum(dim=-1).mean()
                - (q_axa * F.log_softmax(f_axb, dim=-1)).sum(dim=-1).mean()
            )

        za = out_a["z"].float()
        zb = out_b["z"].float()
        smooth_a = (1.0 - F.cosine_similarity(za[:, :-1, :], za[:, 1:, :], dim=-1)).mean()
        smooth_b = (1.0 - F.cosine_similarity(zb[:, :-1, :], zb[:, 1:, :], dim=-1)).mean()
        loss_temp = 0.5 * (smooth_a + smooth_b)

        total = loss_main + loss_aux + temporal_weight * loss_temp
        assigned = flat_la.argmax(dim=-1).detach().cpu().numpy()
        active_util = float(np.unique(assigned).size / flat_la.shape[-1])
        stats = {
            "loss_total": float(total.item()),
            "loss_main": float(loss_main.item()),
            "loss_aux": float(loss_aux.item()),
            "loss_temporal": float(loss_temp.item()),
            "batch_active_util": active_util,
        }
        return total, stats, assigned


def save_lightweight_checkpoint(
    model: nn.Module,
    step: int,
    out_path: Path,
    config: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    health_monitor: TrainingHealthMonitor | None = None,
    sinkhorn_schedule: dict[str, Any] | None = None,
    include_rng_state: bool = True,
) -> float:
    """Atomically save trainable weights, schedule metadata, and optional resume state."""
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    payload: dict[str, Any] = {
        "step": int(step),
        "global_step": int(step),
        "config": config,
        "layer10": raw_model.hubert.encoder.layers[10].state_dict(),
        "layer11": raw_model.hubert.encoder.layers[11].state_dict(),
        "proj_head": raw_model.proj_head.state_dict(),
        "prototypes": raw_model.prototypes.detach().cpu(),
    }
    if raw_model.aux_prototypes is not None:
        payload["aux_prototypes"] = raw_model.aux_prototypes.detach().cpu()
    if sinkhorn_schedule is not None:
        payload["sinkhorn_schedule"] = dict(sinkhorn_schedule)
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state"] = scaler.state_dict()
    if health_monitor is not None:
        payload["best_val_loss"] = float(health_monitor.best_val_loss)
        payload["best_step"] = int(health_monitor.best_step)
        payload["patience_counter"] = int(health_monitor.patience_counter)
        payload["overfit_counter"] = int(health_monitor.overfit_counter)
        payload["prev_val_loss"] = (
            None if health_monitor.prev_val_loss is None else float(health_monitor.prev_val_loss)
        )
    if include_rng_state:
        payload["rng_state"] = _capture_rng_state()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path.stat().st_size / (1024.0 * 1024.0)


def load_lightweight_checkpoint(model: SpinDCModel, ckpt_path: Path, map_location: str = "cpu") -> dict[str, Any]:
    """Load trainable weights from a lightweight Phase 2B checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    model.hubert.encoder.layers[10].load_state_dict(ckpt["layer10"])
    model.hubert.encoder.layers[11].load_state_dict(ckpt["layer11"])
    model.proj_head.load_state_dict(ckpt["proj_head"])
    with torch.no_grad():
        model.prototypes.copy_(ckpt["prototypes"].to(model.prototypes.device))
        if model.aux_prototypes is not None and "aux_prototypes" in ckpt:
            model.aux_prototypes.copy_(ckpt["aux_prototypes"].to(model.aux_prototypes.device))
    return ckpt


def _find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in ckpt_dir.glob("phase2b_step*.pt"):
        m = re.search(r"phase2b_step(\d+)\.pt$", p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    rolling_latest = ckpt_dir / "phase2b_latest.pt"
    if rolling_latest.exists():
        try:
            meta = torch.load(rolling_latest, map_location="cpu", weights_only=True)
            candidates.append((int(meta.get("global_step", meta.get("step", 0))), rolling_latest))
        except Exception:
            pass
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


@torch.no_grad()
def evaluate_validation_split(
    model: nn.Module,
    val_loader: DataLoader,
    device: str,
    use_fp16: bool,
    k_clusters: int,
    temperature: float,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    temporal_weight: float,
    max_val_batches: int = 20,
    sinkhorn_gamma: float = 1.0,
) -> dict[str, float]:
    """Compute validation loss, active cluster utilization, and normalized perplexity."""
    model.eval()
    losses: list[float] = []
    counts = np.zeros(k_clusters, dtype=np.int64)

    for b_idx, (wav_a, wav_b) in enumerate(val_loader):
        if b_idx >= max_val_batches:
            break
        wav_a = wav_a.to(device, non_blocking=(device == "cuda"))
        wav_b = wav_b.to(device, non_blocking=(device == "cuda"))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            out_a = model(wav_a)
            out_b = model(wav_b)
        loss, stats, assigned = compute_dc_spin_loss(
            out_a,
            out_b,
            temperature=temperature,
            sinkhorn_eps=sinkhorn_eps,
            sinkhorn_iters=sinkhorn_iters,
            sinkhorn_gamma=sinkhorn_gamma,
            temporal_weight=temporal_weight,
        )
        losses.append(stats["loss_total"])
        counts += np.bincount(assigned, minlength=k_clusters)

    model.train()
    total_tokens = max(1, int(counts.sum()))
    active_util = float(np.sum(counts > 0) / k_clusters)
    probs = counts[counts > 0] / total_tokens
    entropy_nats = float(-np.sum(probs * np.log(probs)))
    norm_ppl = float(math.exp(entropy_nats) / k_clusters)
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_active_util": active_util,
        "val_norm_perplexity": norm_ppl,
    }


def train_phase2b(args: argparse.Namespace) -> dict[str, Any]:
    """Run safeguarded Phase 2B training and save checkpoints + health logs."""
    sinkhorn_schedule = resolve_and_validate_sinkhorn_schedule(args)
    tail_start_step = sinkhorn_schedule["warmup_steps"] + sinkhorn_schedule["decay_steps"]

    set_all_seeds(SEED)
    device, device_name = resolve_device()
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.data_mode == "librispeech100":
        effective_max_shards = int(getattr(args, "max_shards", 0))
        if args.smoke_test and effective_max_shards == 0:
            effective_max_shards = 2
            print("[Data] Smoke test active: defaulting --max-shards to 2 (< 900 MB)", flush=True)
        train_paths, val_paths, train_spks, val_spks = ensure_librispeech100_splits(
            Path(args.data_root),
            n_val_speakers=15,
            seed=SEED,
            max_shards=effective_max_shards,
        )
    elif args.data_mode == "local_view_b":
        train_paths, val_paths, train_spks, val_spks = load_local_view_b_splits(seed=SEED)
    else:
        raise ValueError(f"Unsupported data_mode: {args.data_mode}")

    mode_label = "exponential" if sinkhorn_schedule["curve"] == "exp" else "constant"
    print(
        f"[Sinkhorn Schedule] mode={mode_label} | start={sinkhorn_schedule['gamma_start']:.3f} | "
        f"end={sinkhorn_schedule['gamma_end']:.3f} | warmup={sinkhorn_schedule['warmup_steps']} | "
        f"decay_steps={sinkhorn_schedule['decay_steps']} | tail_start_step={tail_start_step}",
        flush=True,
    )

    if args.smoke_test:
        train_paths = train_paths[: max(args.batch_size * 2, 16)]
        val_paths = val_paths[: max(args.batch_size, 8)]

    train_dataset = FixedCropSpinDataset(train_paths, crop_samples=CROP_SAMPLES, seed=SEED, deterministic_eval=False)
    val_dataset = FixedCropSpinDataset(val_paths, crop_samples=CROP_SAMPLES, seed=SEED + 999, deterministic_eval=True)

    num_workers = 2 if (device == "cuda" and not args.smoke_test) else 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    model = SpinDCModel(
        num_clusters=args.k,
        aux_clusters=args.aux_k,
        proj_dim=256,
        temperature=args.temperature,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    start_step = 0
    resumed_ckpt: dict[str, Any] | None = None
    if args.resume:
        latest = _find_latest_checkpoint(ckpt_dir)
        if latest is not None:
            resumed_ckpt = load_lightweight_checkpoint(model, latest, map_location="cpu")
            validate_resume_sinkhorn_schedule(resumed_ckpt, sinkhorn_schedule)
            start_step = int(resumed_ckpt.get("global_step", resumed_ckpt["step"]))
            print(f"Resumed from {latest} at step {start_step}", flush=True)

    model = model.to(device)
    use_dp = device == "cuda" and args.multi_gpu and torch.cuda.device_count() > 1
    if use_dp:
        model = nn.DataParallel(model)

    use_fp16 = (device == "cuda") and (args.amp == "fp16")
    trainable_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_list,
        lr=args.lr,
        eps=1e-7 if use_fp16 else 1e-8,
        weight_decay=1e-4,
    )
    if resumed_ckpt is not None and "optimizer_state" in resumed_ckpt:
        optimizer.load_state_dict(resumed_ckpt["optimizer_state"])

    def lr_lambda(step_idx: int) -> float:
        warmup = max(1, int(0.05 * args.max_steps))
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = (step_idx - warmup) / max(1, args.max_steps - warmup)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    for _ in range(start_step):
        scheduler.step()

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    if resumed_ckpt is not None and use_fp16 and resumed_ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(resumed_ckpt["scaler_state"])

    nan_guard = NaNInfGuard(output_dir=out_dir, max_consecutive_scaler_skips=20)
    health_monitor = TrainingHealthMonitor(
        output_dir=out_dir,
        patience=args.patience,
        overfit_gap_threshold=args.overfit_gap_threshold,
    )
    if resumed_ckpt is not None:
        if "best_val_loss" in resumed_ckpt and resumed_ckpt["best_val_loss"] is not None:
            health_monitor.best_val_loss = float(resumed_ckpt["best_val_loss"])
        if "best_step" in resumed_ckpt:
            health_monitor.best_step = int(resumed_ckpt["best_step"])
        if "patience_counter" in resumed_ckpt:
            health_monitor.patience_counter = int(resumed_ckpt["patience_counter"])
        if "overfit_counter" in resumed_ckpt:
            health_monitor.overfit_counter = int(resumed_ckpt["overfit_counter"])
        if "prev_val_loss" in resumed_ckpt:
            health_monitor.prev_val_loss = (
                None if resumed_ckpt["prev_val_loss"] is None else float(resumed_ckpt["prev_val_loss"])
            )
        health_hist_path = out_dir / "health_history.json"
        if health_hist_path.exists():
            try:
                loaded_hist = json.loads(health_hist_path.read_text(encoding="utf-8"))
                if isinstance(loaded_hist, list):
                    health_monitor.history = [r for r in loaded_hist if int(r.get("step", 0)) <= start_step]
            except Exception:
                pass
        _restore_rng_state(resumed_ckpt.get("rng_state"))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.reset_peak_memory_stats()

    config = {
        "k": int(args.k),
        "aux_k": int(args.aux_k),
        "proj_dim": 256,
        "temperature": float(args.temperature),
        "sinkhorn_eps": float(args.sinkhorn_eps),
        "sinkhorn_iters": int(args.sinkhorn_iters),
        "sinkhorn_gamma": float(args.sinkhorn_gamma),
        "sinkhorn_schedule": dict(sinkhorn_schedule),
        "temporal_weight": float(args.temporal_weight),
    }

    t0 = time.perf_counter()
    model.train()
    data_iter = iter(train_loader)
    history: list[dict[str, Any]] = []
    recent_train_losses: list[float] = []
    optimizer.zero_grad()
    steps_completed = start_step
    last_grad_norm = 0.0

    if start_step >= args.max_steps:
        print(
            f"[Phase2B] Checkpoint already at step {start_step} >= max_steps ({args.max_steps}); "
            "nothing left to train.",
            flush=True,
        )

    for step in range(start_step + 1, args.max_steps + 1):
        current_gamma = get_sinkhorn_gamma(
            step=step,
            gamma_start=sinkhorn_schedule["gamma_start"],
            gamma_end=sinkhorn_schedule["gamma_end"],
            warmup_steps=sinkhorn_schedule["warmup_steps"],
            decay_steps=sinkhorn_schedule["decay_steps"],
        )
        accum_stats: list[dict[str, float]] = []
        for _ in range(args.grad_accum):
            try:
                wav_a, wav_b = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                wav_a, wav_b = next(data_iter)

            wav_a = wav_a.to(device, non_blocking=(device == "cuda"))
            wav_b = wav_b.to(device, non_blocking=(device == "cuda"))

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                out_a = model(wav_a)
                out_b = model(wav_b)
            loss, stats, _ = compute_dc_spin_loss(
                out_a,
                out_b,
                temperature=args.temperature,
                sinkhorn_eps=args.sinkhorn_eps,
                sinkhorn_iters=args.sinkhorn_iters,
                sinkhorn_gamma=current_gamma,
                temporal_weight=args.temporal_weight,
            )
            nan_guard.check_tensors(
                {
                    "logits_main_a": out_a["logits_main"],
                    "logits_main_b": out_b["logits_main"],
                    "loss_total": loss,
                    "loss_main": stats["loss_main"],
                    "loss_temporal": stats["loss_temporal"],
                },
                step=step,
                stage="forward_loss",
            )

            scaled_loss = loss / float(args.grad_accum)
            if use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accum_stats.append(stats)

        if use_fp16:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_list, 1.0)
            prev_scale = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            new_scale = float(scaler.get_scale())
            skipped = nan_guard.record_scaler_step(prev_scale, new_scale, step)
            last_grad_norm = 0.0 if skipped else float(
                math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in trainable_list if p.grad is not None))
            )
        else:
            last_grad_norm = nan_guard.check_grad_norm(trainable_list, step=step)
            torch.nn.utils.clip_grad_norm_(trainable_list, 1.0)
            optimizer.step()

        nan_guard.check_model_weights(model, step=step)
        optimizer.zero_grad()
        scheduler.step()
        steps_completed = step

        step_stat = {
            k_stat: round(float(np.mean([s[k_stat] for s in accum_stats])), 5)
            for k_stat in accum_stats[0]
        }
        step_stat["step"] = step
        step_stat["lr"] = round(float(scheduler.get_last_lr()[0]), 7)
        step_stat["grad_norm"] = round(last_grad_norm, 4)
        step_stat["gamma"] = round(float(current_gamma), 6)
        history.append(step_stat)
        recent_train_losses.append(step_stat["loss_total"])

        log_every = 10 if args.smoke_test else 50
        if step == 1 or step % log_every == 0 or step == args.max_steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[Phase2B {device}] step={step}/{args.max_steps} | "
                f"loss={step_stat['loss_total']:.4f} | grad={last_grad_norm:.3f} | "
                f"util={step_stat['batch_active_util']*100:.1f}% | gamma={current_gamma:.3f} | {elapsed:.1f}s",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0:
            save_lightweight_checkpoint(
                model,
                step,
                ckpt_dir / f"phase2b_step{step}.pt",
                config,
                optimizer=optimizer,
                scaler=scaler,
                health_monitor=health_monitor,
                sinkhorn_schedule=sinkhorn_schedule,
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
            val_metrics = evaluate_validation_split(
                model=model,
                val_loader=val_loader,
                device=device,
                use_fp16=use_fp16,
                k_clusters=args.k,
                temperature=args.temperature,
                sinkhorn_eps=args.sinkhorn_eps,
                sinkhorn_iters=args.sinkhorn_iters,
                sinkhorn_gamma=current_gamma,
                temporal_weight=args.temporal_weight,
                max_val_batches=5 if args.smoke_test else 20,
            )
            mean_train_win = float(np.mean(recent_train_losses[-args.eval_every :]))
            ppl_act = compute_active_norm_perplexity(
                val_metrics["val_norm_perplexity"],
                val_metrics["val_active_util"],
            )
            if step >= tail_start_step:
                status = health_monitor.update(
                    step=step,
                    train_loss=mean_train_win,
                    val_loss=val_metrics["val_loss"],
                    val_active_util=val_metrics["val_active_util"],
                    val_norm_perplexity=val_metrics["val_norm_perplexity"],
                    lr=step_stat["lr"],
                    grad_norm=last_grad_norm,
                    scaler_skips=nan_guard.total_scaler_skips,
                )
                health_monitor.history[-1]["gamma"] = round(float(current_gamma), 6)
                health_monitor.history[-1]["ppl_act"] = round(float(ppl_act), 6)
                health_monitor._flush()
            else:
                overfit_gap = float(val_metrics["val_loss"] - mean_train_win)
                gated_row = {
                    "step": int(step),
                    "train_loss": round(float(mean_train_win), 6),
                    "val_loss": round(float(val_metrics["val_loss"]), 6),
                    "overfit_gap": round(overfit_gap, 6),
                    "best_val_loss": None
                    if math.isinf(health_monitor.best_val_loss)
                    else round(health_monitor.best_val_loss, 6),
                    "best_step": int(health_monitor.best_step),
                    "is_new_best": False,
                    "val_active_util": round(float(val_metrics["val_active_util"]), 4),
                    "val_norm_perplexity": round(float(val_metrics["val_norm_perplexity"]), 4),
                    "lr": float(step_stat["lr"]),
                    "grad_norm": round(float(last_grad_norm), 4),
                    "scaler_skips": int(nan_guard.total_scaler_skips),
                    "patience_counter": int(health_monitor.patience_counter),
                    "overfit_counter": int(health_monitor.overfit_counter),
                    "stop_reason": "",
                    "gamma": round(float(current_gamma), 6),
                    "ppl_act": round(float(ppl_act), 6),
                }
                health_monitor.history.append(gated_row)
                health_monitor._flush()
                status = {
                    "is_new_best": False,
                    "should_stop": False,
                    "stop_reason": None,
                    "best_val_loss": health_monitor.best_val_loss,
                    "best_step": health_monitor.best_step,
                    "overfit_gap": overfit_gap,
                    "patience_counter": health_monitor.patience_counter,
                }

            # Always maintain a rolling atomic latest checkpoint (including during warmup/decay)
            save_lightweight_checkpoint(
                model,
                step,
                ckpt_dir / "phase2b_latest.pt",
                config,
                optimizer=optimizer,
                scaler=scaler,
                health_monitor=health_monitor,
                sinkhorn_schedule=sinkhorn_schedule,
            )
            if status["is_new_best"]:
                save_lightweight_checkpoint(
                    model,
                    step,
                    ckpt_dir / "phase2b_best.pt",
                    config,
                    optimizer=optimizer,
                    scaler=scaler,
                    health_monitor=health_monitor,
                    sinkhorn_schedule=sinkhorn_schedule,
                )
            best_str = (
                f"{status['best_val_loss']:.4f}@{status['best_step']}"
                if math.isfinite(status["best_val_loss"])
                else f"gated(tail@{tail_start_step})"
            )
            print(
                f"[Phase2B Val] step={step} | train={mean_train_win:.4f} | "
                f"val={val_metrics['val_loss']:.4f} | gap={status['overfit_gap']:+.4f} | "
                f"util={val_metrics['val_active_util']*100:.1f}% | "
                f"ppl={val_metrics['val_norm_perplexity']:.4f} | "
                f"best={best_str} | gamma={current_gamma:.3f} | ppl_act={ppl_act:.4f}",
                flush=True,
            )
            if status["should_stop"]:
                print(f"[Phase2B EarlyStop] {status['stop_reason']} at step {step}", flush=True)
                break

    if device == "cuda":
        torch.cuda.synchronize()
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    elif device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
        peak_mb = round(torch.xpu.max_memory_allocated() / (1024.0 * 1024.0), 2)
    else:
        peak_mb = 0.0

    total_sec = round(time.perf_counter() - t0, 2)
    final_ckpt = ckpt_dir / "phase2b_final.pt"
    ckpt_mb = round(
        save_lightweight_checkpoint(
            model,
            steps_completed,
            final_ckpt,
            config,
            optimizer=optimizer,
            scaler=scaler,
            health_monitor=health_monitor,
            sinkhorn_schedule=sinkhorn_schedule,
        ),
        2,
    )

    train_log = {
        "device": device,
        "device_name": device_name,
        "amp": "fp16" if use_fp16 else "fp32",
        "multi_gpu_dataparallel": bool(use_dp),
        "data_mode": args.data_mode,
        "n_train_speakers": len(train_spks),
        "n_val_speakers": len(val_spks),
        "n_train_utterances": len(train_paths),
        "n_val_utterances": len(val_paths),
        "smoke_test": bool(args.smoke_test),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "config": config,
        "sinkhorn_schedule": sinkhorn_schedule,
        "steps_completed": int(steps_completed),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "total_elapsed_sec": total_sec,
        "sec_per_step": round(total_sec / max(1, steps_completed - start_step), 3),
        "peak_vram_mb": peak_mb,
        "total_scaler_skips": int(nan_guard.total_scaler_skips),
        "best_val_loss": None if math.isinf(health_monitor.best_val_loss) else round(health_monitor.best_val_loss, 6),
        "best_step": int(health_monitor.best_step),
        "stop_reason": health_monitor.stop_reason or "completed_max_steps",
        "final_checkpoint_path": str(final_ckpt),
        "final_checkpoint_mb": ckpt_mb,
        "loss_start": history[0]["loss_total"] if history else None,
        "loss_end": history[-1]["loss_total"] if history else None,
        "history": history,
        "eval_history": health_monitor.history,
    }
    (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2), encoding="utf-8")
    print(f"PHASE2B_DONE | ckpt={final_ckpt} ({ckpt_mb} MB) | stop={train_log['stop_reason']}")
    return train_log


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 2B Safeguarded Cloud DC-Spin Trainer")
    p.add_argument("--data-mode", choices=["librispeech100", "local_view_b"], default="local_view_b")
    p.add_argument("--data-root", type=str, default=str(ROOT_DIR / "data" / "raw" / "librispeech100"))
    p.add_argument("--max-shards", type=int, default=0, help="0 = all shards (auto-defaults to 2 in --smoke-test)")
    p.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "outputs" / "phase2b"))
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--aux-k", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--sinkhorn-eps", type=float, default=0.08)
    p.add_argument("--sinkhorn-iters", type=int, default=3)
    p.add_argument("--sinkhorn-gamma", type=float, default=1.0)
    p.add_argument("--sinkhorn-gamma-start", type=float, default=None)
    p.add_argument("--sinkhorn-gamma-warmup", type=int, default=0)
    p.add_argument("--sinkhorn-gamma-decay-steps", type=int, default=0)
    p.add_argument("--temporal-weight", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--overfit-gap-threshold", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--amp", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--multi-gpu", action="store_true", default=True)
    p.add_argument("--no-multi-gpu", dest="multi_gpu", action="store_false")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    resolve_and_validate_sinkhorn_schedule(args, emit_warning=False)
    train_phase2b(args)


if __name__ == "__main__":
    main()
