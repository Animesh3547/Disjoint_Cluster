"""Phase 2A: Spin-style top-2-layer pilot with frame-aligned VTLP + EQ perturbation.

Freezes HuBERT CNN + Transformer Layers 0-9, unfreezes only Layers 10-11 +
256-D L2-normalized projection head + K=200 unit-norm prototypes.
Trains strictly on View B fit speakers (16 speakers, 1,119 utterances) and
evaluates strictly on View B unseen_test speakers (24 speakers, 1,584 utterances).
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
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, HubertModel

from eval_stage1 import evaluate_stage1
from phase1_common import (
    MANIFEST_PATH,
    METADATA_CSV_PATH,
    ROOT_DIR,
    SEED,
    clear_device_cache,
    get_active_device,
    load_phase0_alignments,
)

LOCAL_HUBERT_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "models" / "hubert-base-ls960"
PHASE2_OUT_DIR = ROOT_DIR / "outputs" / "phase2"
PHASE2_CACHE_DIR = PHASE2_OUT_DIR / "cache"
PHASE2_CKPT_DIR = PHASE2_OUT_DIR / "checkpoints"
SMOKE_REPORT_PATH = PHASE2_OUT_DIR / "smoke_test_report.json"
PILOT_RESULTS_PATH = PHASE2_OUT_DIR / "spin_pilot_k200_results.json"

NUM_CLUSTERS = 200
PROJ_DIM = 256
TEMPERATURE = 0.1
SINKHORN_EPS = 0.05
SINKHORN_ITERS = 4


def set_all_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def perturb_waveform_vtlp_eq(
    wav_np: np.ndarray,
    rng: np.random.Generator,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """Zero-dependency STFT VTLP formant warping + spectral-tilt/EQ jitter preserving exact length."""
    orig_len = len(wav_np)
    wav_t = torch.from_numpy(wav_np.astype(np.float32))
    window = torch.hann_window(n_fft)
    stft = torch.stft(wav_t, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
    mag = torch.abs(stft)  # (F, T)
    phase = torch.angle(stft)

    n_freq, n_time = mag.shape
    alpha = float(rng.uniform(0.85, 1.15))
    f_hi = 0.85
    freqs = torch.linspace(0.0, 1.0, n_freq)

    # Piecewise-linear VTLP warp mapping target freq -> source freq
    warped = torch.where(
        freqs <= f_hi * min(alpha, 1.0),
        freqs / alpha,
        (freqs - f_hi * min(alpha, 1.0)) * ((1.0 - f_hi * min(alpha, 1.0) / alpha) / max(1e-4, 1.0 - f_hi * min(alpha, 1.0)))
        + (f_hi * min(alpha, 1.0) / alpha),
    )
    warped = torch.clamp(warped, 0.0, 1.0)
    # grid_sample expects coords in [-1, 1] for (x=time, y=freq)
    y_grid = (warped * 2.0 - 1.0)[:, None].expand(n_freq, n_time)
    x_grid = torch.linspace(-1.0, 1.0, n_time)[None, :].expand(n_freq, n_time)
    grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(0)  # (1, F, T, 2)

    mag_warped = F.grid_sample(
        mag.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).squeeze(0).squeeze(0)

    # Smooth spectral-tilt + multi-band EQ jitter (±4 dB)
    tilt_db = float(rng.uniform(-4.0, 4.0))
    eq_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    eq_amp_db = float(rng.uniform(0.0, 3.5))
    gain_db = tilt_db * (freqs - 0.5) + eq_amp_db * torch.sin(2.0 * math.pi * 2.0 * freqs + eq_phase)
    gain = torch.pow(10.0, gain_db / 20.0)[:, None]

    spec_pert = (mag_warped * gain) * torch.exp(1j * phase)
    wav_pert = torch.istft(spec_pert, n_fft=n_fft, hop_length=hop_length, window=window, length=orig_len)
    return wav_pert.numpy().astype(np.float32)


class SpinTop2HuBERT(nn.Module):
    """HuBERT-base with frozen CNN + Layers 0-9, trainable Layers 10-11, proj head, and K=200 prototypes."""

    def __init__(self, num_clusters: int = NUM_CLUSTERS, proj_dim: int = PROJ_DIM) -> None:
        super().__init__()
        local_ok = (LOCAL_HUBERT_DIR / "pytorch_model.bin").exists()
        source = str(LOCAL_HUBERT_DIR) if local_ok else "facebook/hubert-base-ls960"
        self.hubert = HubertModel.from_pretrained(source, local_files_only=local_ok)
        self.hubert.config.mask_time_prob = 0.0
        self.hubert.config.mask_feature_prob = 0.0
        self.hubert.config.layerdrop = 0.0

        # Freeze everything first
        for p in self.hubert.parameters():
            p.requires_grad = False
        # Unfreeze strictly top 2 Transformer layers (10 and 11)
        for layer_idx in (10, 11):
            for p in self.hubert.encoder.layers[layer_idx].parameters():
                p.requires_grad = True

        self.proj_head = nn.Sequential(
            nn.Linear(768, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.prototypes = nn.Parameter(
            F.normalize(torch.randn(num_clusters, proj_dim), dim=-1)
        )

    def train(self, mode: bool = True) -> "SpinTop2HuBERT":
        super().train(mode)
        # Keep frozen backbone modules in eval mode so dropout is disabled there
        self.hubert.feature_extractor.eval()
        self.hubert.feature_projection.eval()
        self.hubert.encoder.pos_conv_embed.eval()
        self.hubert.encoder.layer_norm.eval()
        for idx in range(10):
            self.hubert.encoder.layers[idx].eval()
        return self

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.hubert(input_values)
        hid = out.last_hidden_state  # (B, T, 768)
        z = F.normalize(self.proj_head(hid), dim=-1)
        proto_norm = F.normalize(self.prototypes, dim=-1)
        logits = torch.matmul(z, proto_norm.t()) / TEMPERATURE
        return z, logits


@torch.no_grad()
def sinkhorn_knopp_log(logits: torch.Tensor, eps: float = SINKHORN_EPS, n_iters: int = SINKHORN_ITERS) -> torch.Tensor:
    """Numerically stable log-space Sinkhorn-Knopp balanced target assignment (N, K)."""
    log_q = (logits.detach() * TEMPERATURE) / eps
    log_q = log_q - torch.amax(log_q, dim=-1, keepdim=True)
    n_tokens, k_clusters = log_q.shape
    log_n = math.log(n_tokens)
    log_k = math.log(k_clusters)
    for _ in range(n_iters):
        # Equal column mass (balanced cluster usage across batch)
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) + (log_n - log_k)
        # Row stochastic (each token sums to 1)
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return torch.exp(log_q)


def swapped_spin_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric swapped cross-entropy against Sinkhorn-balanced targets."""
    flat_a = logits_a.reshape(-1, logits_a.shape[-1])
    flat_b = logits_b.reshape(-1, logits_b.shape[-1])
    q_a = sinkhorn_knopp_log(flat_a)
    q_b = sinkhorn_knopp_log(flat_b)
    loss_ab = -(q_b * F.log_softmax(flat_a, dim=-1)).sum(dim=-1).mean()
    loss_ba = -(q_a * F.log_softmax(flat_b, dim=-1)).sum(dim=-1).mean()
    return 0.5 * (loss_ab + loss_ba)


def _normalize_waveform(wav: np.ndarray) -> torch.Tensor:
    """Per-utterance zero-mean unit-variance normalization matching HuBERT preprocessor."""
    mean = float(wav.mean())
    std = float(wav.std())
    normed = (wav - mean) / max(std, 1e-5)
    return torch.from_numpy(normed.astype(np.float32)).unsqueeze(0)


def _peak_device_mb(device: str) -> float:
    if device == "xpu" and hasattr(torch, "xpu"):
        return round(torch.xpu.max_memory_allocated() / (1024.0 * 1024.0), 2)
    return 0.0


def run_smoke_test() -> dict[str, Any]:
    """Run mandatory 5-step Phase 2A smoke test gate on active device."""
    set_all_seeds(SEED)
    device, device_name = get_active_device()
    if device == "xpu":
        torch.xpu.reset_peak_memory_stats()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    phone_by_utt = load_phase0_alignments()

    view_b = manifest["views"]["local_kmeans_disjoint_16_24"]
    fit_spks = set(view_b["fit"]["speaker_ids"])
    test_spks = set(view_b["unseen_test"]["speaker_ids"])
    df_fit_8 = df[df["speaker_id"].isin(fit_spks)].head(8).reset_index(drop=True)
    # 10 unseen test clips across >=2 speakers (at least 2 utts per speaker) for Gate 2 compatibility
    df_test_sub = df[df["speaker_id"].isin(test_spks)]
    spk_list = sorted(df_test_sub["speaker_id"].unique())[:3]
    df_test_10 = pd.concat([df_test_sub[df_test_sub["speaker_id"] == s].head(4) for s in spk_list], ignore_index=True).head(10)

    model = SpinTop2HuBERT().to(device)

    # Gate A: Trainable vs frozen parameter audit
    frozen_names_bad = []
    for name, p in model.hubert.named_parameters():
        is_top2 = name.startswith("encoder.layers.10.") or name.startswith("encoder.layers.11.")
        if is_top2 and not p.requires_grad:
            frozen_names_bad.append(f"unfrozen_expected:{name}")
        if not is_top2 and p.requires_grad:
            frozen_names_bad.append(f"frozen_expected:{name}")
    assert not frozen_names_bad, f"Parameter freeze mismatch: {frozen_names_bad}"
    assert all(p.requires_grad for p in model.proj_head.parameters())
    assert model.prototypes.requires_grad

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Gate B: 1-to-1 frame match & zero NaN/Inf on 4 clips
    rng = np.random.default_rng(SEED)
    pairs_8: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, row in enumerate(df_fit_8.itertuples(index=False)):
        wav, _ = sf.read(ROOT_DIR / row.wav_path, dtype="float32", always_2d=False)
        wav_p = perturb_waveform_vtlp_eq(wav, rng)
        assert len(wav_p) == len(wav)
        x_o = _normalize_waveform(wav).to(device)
        x_p = _normalize_waveform(wav_p).to(device)
        if idx < 4:
            with torch.no_grad():
                _, la = model(x_o)
                _, lb = model(x_p)
            assert la.shape == lb.shape
            assert la.shape[1] == len(phone_by_utt[row.utterance_id])
            assert torch.isfinite(la).all() and torch.isfinite(lb).all()
        pairs_8.append((x_o, x_p))

    # Gate C: 30-step single-batch overfit check
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
    losses: list[float] = []
    t_overfit0 = time.perf_counter()
    for step in range(30):
        opt.zero_grad()
        acc_loss = 0.0
        all_logits_a: list[torch.Tensor] = []
        all_logits_b: list[torch.Tensor] = []
        for x_o, x_p in pairs_8:
            _, la = model(x_o)
            _, lb = model(x_p)
            all_logits_a.append(la.squeeze(0))
            all_logits_b.append(lb.squeeze(0))
        cat_a = torch.cat(all_logits_a, dim=0)
        cat_b = torch.cat(all_logits_b, dim=0)
        loss = swapped_spin_loss(cat_a, cat_b)
        loss.backward()

        if step == 0:
            l11_grad = sum(p.grad.abs().sum().item() for p in model.hubert.encoder.layers[11].parameters() if p.grad is not None)
            proto_grad = float(model.prototypes.grad.abs().sum().item())
            assert l11_grad > 0.0, "Zero gradient in Layer 11"
            assert proto_grad > 0.0, "Zero gradient in codebook prototypes"

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(float(loss.item()))

    if device == "xpu":
        torch.xpu.synchronize()
    sec_per_step = (time.perf_counter() - t_overfit0) / 30.0
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    with torch.no_grad():
        active_ids = torch.cat([model(x_o)[1].squeeze(0).argmax(dim=-1) for x_o, _ in pairs_8]).unique()
        smoke_util = len(active_ids) / NUM_CLUSTERS
    assert smoke_util > 0.50, f"Codebook collapsed during smoke overfit: util={smoke_util:.2%}"

    # Gate D: Save smoke checkpoint, reload in eval(), run hard argmax into eval_stage1
    PHASE2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    smoke_ckpt = PHASE2_CKPT_DIR / "smoke_ckpt.pt"
    torch.save(
        {
            "hubert_top2": {
                "layer10": model.hubert.encoder.layers[10].state_dict(),
                "layer11": model.hubert.encoder.layers[11].state_dict(),
            },
            "proj_head": model.proj_head.state_dict(),
            "prototypes": model.prototypes.detach().cpu(),
        },
        smoke_ckpt,
    )
    del model, opt
    clear_device_cache(device)

    reloaded = SpinTop2HuBERT().to(device)
    ckpt = torch.load(smoke_ckpt, map_location="cpu", weights_only=True)
    reloaded.hubert.encoder.layers[10].load_state_dict(ckpt["hubert_top2"]["layer10"])
    reloaded.hubert.encoder.layers[11].load_state_dict(ckpt["hubert_top2"]["layer11"])
    reloaded.proj_head.load_state_dict(ckpt["proj_head"])
    with torch.no_grad():
        reloaded.prototypes.copy_(ckpt["prototypes"].to(device))
    reloaded.eval()

    c_seqs, p_seqs, s_ids = [], [], []
    with torch.no_grad():
        for row in df_test_10.itertuples(index=False):
            wav, _ = sf.read(ROOT_DIR / row.wav_path, dtype="float32", always_2d=False)
            _, logits = reloaded(_normalize_waveform(wav).to(device))
            c_ids = logits.squeeze(0).argmax(dim=-1).cpu().numpy().astype(np.int32)
            ph = phone_by_utt[row.utterance_id][: len(c_ids)]
            c_seqs.append(c_ids[: len(ph)])
            p_seqs.append(ph)
            s_ids.append(row.speaker_id)

    s1 = evaluate_stage1(c_seqs, p_seqs, s_ids, num_clusters=NUM_CLUSTERS, seed=SEED, n_probe_splits=2)
    assert s1["gate1_zero_overlap"]["zero_overlap_verified"] is True

    peak_mb = _peak_device_mb(device)
    report = {
        "device": device,
        "device_name": device_name,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        "overfit_loss_start": round(losses[0], 4),
        "overfit_loss_end": round(losses[-1], 4),
        "overfit_active_utilization": round(smoke_util, 4),
        "sec_per_step_8utts": round(sec_per_step, 3),
        "peak_device_mb": peak_mb,
        "reloaded_zero_overlap_verified": True,
    }
    PHASE2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    SMOKE_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PHASE2_SMOKE_OK:", json.dumps(report))
    return report


def run_pilot_training(max_steps: int = 1500, max_wall_minutes: float = 35.0, batch_size: int = 4) -> dict[str, Any]:
    """Train Spin Top-2-Layer pilot on View B fit speakers and evaluate on 24 unseen speakers."""
    set_all_seeds(SEED)
    device, device_name = get_active_device()
    if device == "xpu":
        torch.xpu.reset_peak_memory_stats()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    phone_by_utt = load_phase0_alignments()

    view_b = manifest["views"]["local_kmeans_disjoint_16_24"]
    fit_spks = set(view_b["fit"]["speaker_ids"])
    test_spks = set(view_b["unseen_test"]["speaker_ids"])
    assert fit_spks.isdisjoint(test_spks)

    df_fit = df[df["speaker_id"].isin(fit_spks)].sort_values("utterance_id").reset_index(drop=True)
    df_test = df[df["speaker_id"].isin(test_spks)].sort_values("utterance_id").reset_index(drop=True)

    # Preload fit waveforms into RAM (~2.15h * 16k * 4B ≈ 495 MB) for zero disk-I/O overhead
    fit_wavs = [
        sf.read(ROOT_DIR / r.wav_path, dtype="float32", always_2d=False)[0]
        for r in df_fit.itertuples(index=False)
    ]

    model = SpinTop2HuBERT().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in trainable)

    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=2e-5)

    rng = np.random.default_rng(SEED)
    PHASE2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    t_train_0 = time.perf_counter()
    max_wall_sec = max_wall_minutes * 60.0
    model.train()
    loss_history: list[float] = []
    steps_completed = 0

    for step in range(1, max_steps + 1):
        if time.perf_counter() - t_train_0 >= max_wall_sec:
            print(f"[Phase2A] Reached {max_wall_minutes} min wall-clock cap at step {steps_completed}", flush=True)
            break

        batch_idx = rng.choice(len(fit_wavs), size=batch_size, replace=False)
        optimizer.zero_grad()
        logits_orig_list: list[torch.Tensor] = []
        logits_pert_list: list[torch.Tensor] = []

        for idx in batch_idx:
            wav = fit_wavs[int(idx)]
            # Crop long clips > 10s randomly to keep XPU memory bounded and steps fast
            if len(wav) > 160000:
                start_s = int(rng.integers(0, len(wav) - 160000))
                wav = wav[start_s : start_s + 160000]
            wav_p = perturb_waveform_vtlp_eq(wav, rng)
            _, la = model(_normalize_waveform(wav).to(device))
            _, lb = model(_normalize_waveform(wav_p).to(device))
            logits_orig_list.append(la.squeeze(0))
            logits_pert_list.append(lb.squeeze(0))

        loss = swapped_spin_loss(torch.cat(logits_orig_list, dim=0), torch.cat(logits_pert_list, dim=0))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        steps_completed = step
        loss_history.append(float(loss.item()))

        if step % 100 == 0 or step == max_steps:
            avg_l = float(np.mean(loss_history[-100:]))
            elapsed = time.perf_counter() - t_train_0
            print(f"[Phase2A] step={step}/{max_steps} | avg_loss={avg_l:.4f} | elapsed={elapsed:.1f}s", flush=True)

        if step % 500 == 0 or step == max_steps:
            ckpt_path = PHASE2_CKPT_DIR / f"spin_step_{step}.pt"
            torch.save(
                {
                    "step": step,
                    "layer10": model.hubert.encoder.layers[10].state_dict(),
                    "layer11": model.hubert.encoder.layers[11].state_dict(),
                    "proj_head": model.proj_head.state_dict(),
                    "prototypes": model.prototypes.detach().cpu(),
                },
                ckpt_path,
            )

    if device == "xpu":
        torch.xpu.synchronize()
    train_sec = time.perf_counter() - t_train_0

    # Evaluate final model on all 24 unseen View B test speakers (1,584 utterances)
    model.eval()
    t_eval_0 = time.perf_counter()
    cluster_seqs: list[np.ndarray] = []
    phone_seqs: list[np.ndarray] = []
    posteriors_list: list[np.ndarray] = []
    test_speaker_ids: list[str] = []
    test_embed_list: list[np.ndarray] = []
    test_phones_flat_list: list[np.ndarray] = []
    offsets = [0]

    with torch.no_grad():
        for idx, row in enumerate(df_test.itertuples(index=False), start=1):
            wav, _ = sf.read(ROOT_DIR / row.wav_path, dtype="float32", always_2d=False)
            z, logits = model(_normalize_waveform(wav).to(device))
            z_np = z.squeeze(0).cpu().numpy().astype(np.float32)
            logits_np = logits.squeeze(0).cpu().numpy().astype(np.float64)

            ph = phone_by_utt[row.utterance_id]
            min_len = min(len(logits_np), len(ph))
            z_np = z_np[:min_len]
            logits_np = logits_np[:min_len]
            ph = ph[:min_len].astype(np.int32)

            hard_ids = logits_np.argmax(axis=-1).astype(np.int32)
            # Softmax posteriors for Gate 1 margin & entropy diagnostics
            shifted = logits_np - logits_np.max(axis=-1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum(axis=-1, keepdims=True)

            cluster_seqs.append(hard_ids)
            phone_seqs.append(ph)
            posteriors_list.append(probs)
            test_speaker_ids.append(row.speaker_id)
            test_embed_list.append(z_np)
            test_phones_flat_list.append(ph)
            offsets.append(offsets[-1] + min_len)

        codebook_mat = F.normalize(model.prototypes.detach(), dim=-1).cpu().numpy().astype(np.float64)

    eval_infer_sec = time.perf_counter() - t_eval_0
    clear_device_cache(device)

    np.save(PHASE2_CACHE_DIR / "spin_k200_test_frames.npy", np.concatenate(test_embed_list, axis=0))
    np.savez(
        PHASE2_CACHE_DIR / "spin_k200_test_meta.npz",
        utterance_ids=np.asarray(df_test["utterance_id"].tolist(), dtype=str),
        speaker_ids=np.asarray(test_speaker_ids, dtype=str),
        offsets=np.asarray(offsets, dtype=np.int64),
        cluster_ids_flat=np.concatenate(cluster_seqs, axis=0),
        phones_flat=np.concatenate(test_phones_flat_list, axis=0),
    )

    stage1_report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=test_speaker_ids,
        num_clusters=NUM_CLUSTERS,
        codebook_centroids=codebook_mat,
        posteriors=posteriors_list,
        frame_rate_hz=50.0,
        seed=SEED,
        n_probe_splits=5,
        max_abx_triplets=1000,
    )

    payload = {
        "model": "Spin-style Top-2-Layer HuBERT (Layers 10-11 + 256-D Head + K=200 Prototypes)",
        "device": device,
        "device_name": device_name,
        "seed": SEED,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        "steps_completed": int(steps_completed),
        "target_steps": int(max_steps),
        "batch_size": int(batch_size),
        "train_runtime_sec": round(train_sec, 2),
        "sec_per_step": round(train_sec / max(1, steps_completed), 3),
        "eval_infer_sec": round(eval_infer_sec, 2),
        "peak_device_mb": _peak_device_mb(device),
        "loss_initial_50": round(float(np.mean(loss_history[:50])), 4) if loss_history else None,
        "loss_final_50": round(float(np.mean(loss_history[-50:])), 4) if loss_history else None,
        "stage1_metrics": stage1_report,
    }
    PILOT_RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"PHASE2_PILOT_DONE | steps={steps_completed} | "
        f"lin_spk={stage1_report['gate2_speaker_erasure']['linear_probe_accuracy']:.4f} | "
        f"mlp_spk={stage1_report['gate2_speaker_erasure']['mlp_probe_accuracy']:.4f} | "
        f"EER={stage1_report['gate2_speaker_erasure']['verification_eer_pct']:.2f}% | "
        f"PNMI={stage1_report['gate3_phonetic_grouping']['pnmi']:.4f} | "
        f"erank={stage1_report['gate4_codebook_health']['effective_rank']:.2f}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2A Spin-style top-2-layer pilot")
    parser.add_argument("--smoke-test", action="store_true", help="Run 5-step smoke test gate")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--max-wall-minutes", type=float, default=35.0)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
    else:
        run_pilot_training(
            max_steps=args.max_steps,
            max_wall_minutes=args.max_wall_minutes,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
