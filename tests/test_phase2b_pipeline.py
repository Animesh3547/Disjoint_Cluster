"""Tests for Phase 2B voicing-safe perturbation, 3-way split guard, NaN/overfit guards, smoke round-trip, and notebook."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from eval_phase2b_checkpoint import evaluate_checkpoint
from train_phase2b_cloud import (
    SpinDCModel,
    ensure_librispeech100_splits,
    load_dev_clean_speaker_ids,
    load_lightweight_checkpoint,
    perturb_waveform_voicing_safe,
    resolve_device,
    save_lightweight_checkpoint,
    train_phase2b,
)
from training_guards import (
    NaNInfGuard,
    TrainingHealthMonitor,
    TrainingPoisonedError,
    assert_three_way_speaker_disjoint,
)

NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "phase2b_cloud_runner.ipynb"


def test_1_voicing_safe_perturbation_preserves_low_band_and_shifts_formants() -> None:
    """Assert < 350 Hz voicing energy is preserved while upper formants shift and length matches 1:1."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (
        0.7 * np.sin(2.0 * np.pi * 150.0 * t)
        + 0.4 * np.sin(2.0 * np.pi * 1500.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 2800.0 * t)
    ).astype(np.float32)

    rng = np.random.default_rng(42)
    pert = perturb_waveform_voicing_safe(sig, rng, sample_rate=sr, alpha_override=1.12)
    assert len(pert) == len(sig)

    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    spec_orig = np.abs(np.fft.rfft(sig)) ** 2
    spec_pert = np.abs(np.fft.rfft(pert)) ** 2

    low_mask = freqs < 350.0
    rel_diff = abs(float(spec_pert[low_mask].sum()) - float(spec_orig[low_mask].sum())) / float(spec_orig[low_mask].sum())
    assert rel_diff < 0.05

    upper_mask = (freqs >= 1200.0) & (freqs <= 3500.0)
    upper_freqs = freqs[upper_mask]
    peak_orig = float(upper_freqs[np.argmax(spec_orig[upper_mask])])
    peak_pert = float(upper_freqs[np.argmax(spec_pert[upper_mask])])
    assert abs(peak_pert - peak_orig) >= 80.0


def test_2_three_way_speaker_leakage_guard() -> None:
    """Confirm 3-way disjointness blocks any overlap across train, val, or dev-clean."""
    dev_clean_spks = load_dev_clean_speaker_ids()
    assert len(dev_clean_spks) == 40
    assert_three_way_speaker_disjoint({"1001", "1002"}, {"2001", "2002"}, dev_clean_spks)

    leaked_dev = sorted(dev_clean_spks)[0]
    with pytest.raises(ValueError, match="disjointness"):
        assert_three_way_speaker_disjoint({"1001", leaked_dev}, {"2001"}, dev_clean_spks)
    with pytest.raises(ValueError, match="disjointness"):
        assert_three_way_speaker_disjoint({"1001", "2001"}, {"2001"}, dev_clean_spks)
    with pytest.raises(ValueError, match="disjointness"):
        assert_three_way_speaker_disjoint({"1001"}, {leaked_dev}, dev_clean_spks)


def test_3_nan_poisoning_fail_fast_preserves_best_checkpoint(tmp_path: Path) -> None:
    """Inject NaN into loss & trainable param; verify fail-fast report and untouched best ckpt."""
    best_ckpt = tmp_path / "phase2b_best.pt"
    sentinel_bytes = b"HEALTHY_BEST_CHECKPOINT_V1"
    best_ckpt.write_bytes(sentinel_bytes)

    guard = NaNInfGuard(output_dir=tmp_path)
    with pytest.raises(TrainingPoisonedError, match="NaN/Inf"):
        guard.check_tensors({"loss_total": torch.tensor(float("nan"))}, step=12, stage="forward_loss")

    incident_path = tmp_path / "nan_incident_report.json"
    assert incident_path.exists()
    inc = json.loads(incident_path.read_text(encoding="utf-8"))
    assert inc["step"] == 12
    assert inc["stage"] == "forward_loss"
    assert "loss_total" in inc["offenders"]
    assert best_ckpt.read_bytes() == sentinel_bytes

    # Inject NaN into a trainable model parameter
    incident_path.unlink()
    toy = nn.Linear(4, 2)
    with torch.no_grad():
        toy.weight[0, 0] = float("nan")
    with pytest.raises(TrainingPoisonedError, match="NaN/Inf"):
        guard.check_model_weights(toy, step=13)
    inc2 = json.loads(incident_path.read_text(encoding="utf-8"))
    assert inc2["step"] == 13
    assert inc2["stage"] == "model_weights"
    assert "weight" in inc2["offenders"]
    assert best_ckpt.read_bytes() == sentinel_bytes


def test_4_early_stopping_and_overfit_watchdog(tmp_path: Path) -> None:
    """Verify best_val_loss tracking, patience early stop, and overfit-gap watchdog."""
    # Case A: Improving -> plateauing -> early stopping at patience=3
    dir_a = tmp_path / "early_stop"
    mon_a = TrainingHealthMonitor(output_dir=dir_a, patience=3, overfit_gap_threshold=0.50, overfit_patience=5)
    traj_a = [
        (100, 2.50, 2.60),
        (200, 1.90, 2.00),  # best @ 200 (2.00)
        (300, 1.80, 2.02),  # patience 1
        (400, 1.75, 2.01),  # patience 2
        (500, 1.70, 2.03),  # patience 3 -> stop
    ]
    last_status = {}
    for step, tr, va in traj_a:
        last_status = mon_a.update(step, tr, va, 0.95, 0.85, 1e-4, 0.5)
    assert last_status["should_stop"] is True
    assert last_status["best_val_loss"] == pytest.approx(2.00, abs=1e-6)
    assert last_status["best_step"] == 200
    assert last_status["stop_reason"] == "early_stopping_patience_3"

    # Case B: Widening overfit gap + rising val_loss -> overfit watchdog triggers before patience=10
    dir_b = tmp_path / "overfit"
    mon_b = TrainingHealthMonitor(output_dir=dir_b, patience=10, overfit_gap_threshold=0.35, overfit_patience=2)
    s1 = mon_b.update(100, 1.50, 1.60, 0.95, 0.85, 1e-4, 0.5)  # best=1.60
    s2 = mon_b.update(200, 1.20, 1.70, 0.95, 0.85, 1e-4, 0.5)  # gap=0.50 > 0.35 & rising -> overfit 1
    s3 = mon_b.update(300, 1.00, 1.85, 0.95, 0.85, 1e-4, 0.5)  # gap=0.85 > 0.35 & rising -> overfit 2 -> stop
    assert not s1["should_stop"] and not s2["should_stop"]
    assert s3["should_stop"] is True
    assert s3["best_val_loss"] == pytest.approx(1.60, abs=1e-6)
    assert "overfit_watchdog_gap" in str(s3["stop_reason"])


def test_5_end_to_end_smoke_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Run 6-step smoke (--eval-every 3 --save-every 3), verify < 75 MB ckpts, reload & Gate 1."""
    out_dir = tmp_path / "phase2b_smoke"
    args = SimpleNamespace(
        data_mode="local_view_b",
        data_root=str(ROOT_DIR / "data" / "raw" / "librispeech100"),
        output_dir=str(out_dir),
        k=200,
        aux_k=2048,
        temperature=0.1,
        sinkhorn_eps=0.08,
        sinkhorn_iters=3,
        temporal_weight=0.1,
        batch_size=4,
        grad_accum=1,
        max_steps=6,
        eval_every=3,
        save_every=3,
        patience=5,
        overfit_gap_threshold=0.35,
        lr=2e-4,
        amp="fp32",
        multi_gpu=False,
        resume=False,
        smoke_test=True,
    )
    train_log = train_phase2b(args)
    assert train_log["steps_completed"] == 6
    assert (out_dir / "health_history.json").exists()
    assert (out_dir / "health_history.csv").exists()
    assert not (out_dir / "nan_incident_report.json").exists()

    ckpt_best = out_dir / "checkpoints" / "phase2b_best.pt"
    ckpt_step3 = out_dir / "checkpoints" / "phase2b_step3.pt"
    ckpt_final = Path(train_log["final_checkpoint_path"])
    for ckpt in (ckpt_best, ckpt_step3, ckpt_final):
        assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
        mb = ckpt.stat().st_size / (1024.0 * 1024.0)
        assert mb < 75.0, f"{ckpt.name} too large: {mb:.2f} MB"

    device, _ = resolve_device()
    m1 = SpinDCModel(num_clusters=200, aux_clusters=2048, proj_dim=256, temperature=0.1)
    for name, p in m1.hubert.named_parameters():
        is_top2 = name.startswith("encoder.layers.10.") or name.startswith("encoder.layers.11.")
        assert p.requires_grad == is_top2

    load_lightweight_checkpoint(m1, ckpt_best, map_location="cpu")
    m1.to(device).eval()
    m2 = SpinDCModel(num_clusters=200, aux_clusters=2048, proj_dim=256, temperature=0.1)
    re_ckpt = tmp_path / "re_saved.pt"
    save_lightweight_checkpoint(m1, step=3, out_path=re_ckpt, config=train_log["config"])
    load_lightweight_checkpoint(m2, re_ckpt, map_location="cpu")
    m2.to(device).eval()

    dummy_wav = torch.randn(1, 32000, device=device)
    with torch.no_grad():
        l1 = m1(dummy_wav)["logits_main"].cpu()
        l2 = m2(dummy_wav)["logits_main"].cpu()
    assert float(torch.max(torch.abs(l1 - l2)).item()) < 1e-5

    eval_res = evaluate_checkpoint(
        checkpoint_path=ckpt_best,
        output_path=tmp_path / "smoke_5gate.json",
        run_name="smoke_best",
        smoke_test=True,
    )
    sm = eval_res["stage1_metrics"]
    assert sm["gate1_zero_overlap"]["zero_overlap_verified"] is True
    assert "gate5_phonetic_disjointness_and_stability" in sm


def test_6_cloud_notebook_valid_nbformat() -> None:
    """Assert notebooks/phase2b_cloud_runner.ipynb has 6 valid Python cells and live streaming."""
    assert NOTEBOOK_PATH.exists(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    full_src = ""
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src)
        assert len(src.strip()) > 0, f"Empty code cell {idx}"
        full_src += src + "\n"
    assert "PYTHONUNBUFFERED" in full_src
    assert '"-u"' in full_src
    assert "/tmp/data_ls100" in full_src


def test_7_hf_parquet_shard_cap_and_soundfile_decode(tmp_path: Path) -> None:
    """Verify max_shards cap, soundfile.read(BytesIO) FLAC decode, and 3-way split."""
    pq_dir = tmp_path / "clean" / "train.100"
    pq_dir.mkdir(parents=True, exist_ok=True)
    dev_spks = load_dev_clean_speaker_ids()

    sig = (0.1 * np.sin(2.0 * np.pi * 220.0 * np.arange(16000) / 16000)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, 16000, format="FLAC")
    flac_bytes = buf.getvalue()

    for shard_idx in range(3):
        rows = []
        for s_off in range(2):
            spk = 90000 + shard_idx * 10 + s_off
            assert str(spk) not in dev_spks
            rows.append({
                "id": f"{spk}-1000-0000",
                "speaker_id": spk,
                "audio": {"bytes": flac_bytes, "path": f"{spk}-1000-0000.flac"},
            })
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, pq_dir / f"{shard_idx:04d}.parquet")

    train_p, val_p, train_s, val_s = ensure_librispeech100_splits(
        tmp_path, n_val_speakers=1, seed=42, max_shards=2
    )
    assert len(train_s | val_s) == 4
    assert "90020" not in (train_s | val_s)
    assert len(train_p) + len(val_p) == 4
    assert train_s.isdisjoint(val_s)
    assert (train_s | val_s).isdisjoint(dev_spks)


def test_8_phase2b_pitch_diagnostics_and_figures_valid() -> None:
    """Assert phase2b_pitch_diagnostics.json, fig7-fig9, and WORKSTATION_PROOF_PACKET.md exist and are finite."""
    diag_path = ROOT_DIR / "outputs" / "phase2b" / "phase2b_pitch_diagnostics.json"
    packet_path = ROOT_DIR / "Docs" / "WORKSTATION_PROOF_PACKET.md"
    figs = [
        ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig7_phase2b_training_curves.png",
        ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig8_phase2b_frontier_progression.png",
        ROOT_DIR / "outputs" / "phase2b" / "figures" / "fig9_phase2b_before_vs_after_pca_tsne.png",
    ]
    assert diag_path.exists(), f"Missing {diag_path}"
    assert packet_path.exists(), f"Missing {packet_path}"
    for f in figs:
        assert f.exists() and f.stat().st_size > 10000, f"Missing or empty figure: {f}"

    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    for row in diag["token_flicker_and_duration"]:
        assert np.isfinite(row["dedup_bitrate_bps"])
        assert np.isfinite(row["dedup_tokens_per_sec"])
        assert np.isfinite(row["mean_segment_duration_ms"])
        assert row["mean_segment_duration_ms"] > 0.0

    for fam in ("Stops", "Fricatives", "Affricates", "Nasals/Liquids", "Vowels"):
        assert fam in diag["articulatory_family_collisions"]
    assert diag["phase3a_data_readiness"]["mrt_file_count"] >= 0
    assert diag["phase3a_data_readiness"]["vctk_file_count"] >= 0
