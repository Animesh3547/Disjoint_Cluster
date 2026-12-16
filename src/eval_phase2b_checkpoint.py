"""Local 5-Gate Evaluator for Phase 2B Lightweight Checkpoints.

Reconstructs HuBERT-base + saved trainable Layers 10-11, projection head, and
codebook prototypes from a ~58 MB checkpoint, runs hard argmax inference on
View B unseen_test (24 speakers, 1,584 utterances), computes all 5 Gates via
src/eval_stage1.py, and prints a delta table vs. Frozen HuBERT-L9 (K=200),
Phase 2A Spin Pilot (K=200), and the Oracle Phoneme Floor.
"""

from __future__ import annotations

import argparse
import gc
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
import torch.nn.functional as F

from eval_stage1 import evaluate_stage1
from phase1_common import (
    ALIGNMENT_NPZ_PATH,
    MANIFEST_PATH,
    METADATA_CSV_PATH,
    PARQUET_PATH,
    ROOT_DIR,
    SEED,
    clear_device_cache,
    load_phase0_alignments,
)
from train_phase2b_cloud import SpinDCModel, _normalize_tensor_wav, load_lightweight_checkpoint, resolve_device

PHASE1_SB_PATH = ROOT_DIR / "outputs" / "phase1" / "phase1_full_scoreboard.json"
PHASE2A_PATH = ROOT_DIR / "outputs" / "phase2" / "spin_pilot_k200_results.json"
GATE5_SB_PATH = ROOT_DIR / "outputs" / "phase2" / "gate5_full_scoreboard.json"


def _load_word_segments_for_utts(
    cluster_seqs: list[np.ndarray],
    utterance_ids: list[str],
    speaker_ids: list[str],
) -> list[tuple[np.ndarray, str, str]] | None:
    if not PARQUET_PATH.exists():
        return None
    utt_set = set(utterance_ids)
    table = pq.read_table(PARQUET_PATH, columns=["id", "words"])
    words_by_utt: dict[str, list[dict[str, Any]]] = {}
    for batch in table.to_batches(max_chunksize=512):
        for row in batch.to_pylist():
            uid = str(row["id"])
            if uid in utt_set:
                words_by_utt[uid] = row.get("words") or []

    segments: list[tuple[np.ndarray, str, str]] = []
    for c_seq, uid, spk in zip(cluster_seqs, utterance_ids, speaker_ids):
        n_frames = len(c_seq)
        for w in words_by_utt.get(uid, []):
            i0 = max(0, math.ceil((float(w["start"]) - 0.0125) / 0.02))
            i1 = min(n_frames, math.ceil((float(w["end"]) - 0.0125) / 0.02))
            if i0 < i1:
                segments.append((c_seq[i0:i1], str(w["word"]), spk))
    return segments


def evaluate_checkpoint(
    checkpoint_path: Path,
    output_path: Path | None = None,
    run_name: str | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Load a Phase 2B checkpoint, infer on View B unseen_test, and compute Gates 1-5."""
    t0 = time.perf_counter()
    device, device_name = resolve_device()

    ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt_meta.get("config", {})
    num_clusters = int(cfg.get("k", 200))
    proj_dim = int(cfg.get("proj_dim", 256))
    temperature = float(cfg.get("temperature", 0.1))

    # Discard auxiliary K_aux=2048 head at inference to save VRAM & compute
    model = SpinDCModel(
        num_clusters=num_clusters,
        aux_clusters=0,
        proj_dim=proj_dim,
        temperature=temperature,
    )
    load_lightweight_checkpoint(model, checkpoint_path, map_location="cpu")
    model.to(device)
    model.eval()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    test_spks = set(manifest["views"]["local_kmeans_disjoint_16_24"]["unseen_test"]["speaker_ids"])
    df = pd.read_csv(METADATA_CSV_PATH, dtype={"utterance_id": str, "speaker_id": str})
    df_test = df[df["speaker_id"].isin(test_spks)].sort_values("utterance_id").reset_index(drop=True)

    if smoke_test:
        spk_list = sorted(df_test["speaker_id"].unique())[:3]
        df_test = pd.concat(
            [df_test[df_test["speaker_id"] == s].head(4) for s in spk_list], ignore_index=True
        ).head(10)

    phone_by_utt = load_phase0_alignments()
    npz_align = np.load(ALIGNMENT_NPZ_PATH, allow_pickle=False)
    phone_vocab = [str(x) for x in npz_align["base_phone_vocab"].tolist()]

    cluster_seqs: list[np.ndarray] = []
    phone_seqs: list[np.ndarray] = []
    frame_embs: list[np.ndarray] = []
    test_speakers: list[str] = []
    test_utts: list[str] = []

    # Stream Gate 1 posterior entropy & top1-top2 margin in O(1) memory
    ent_sum = 0.0
    margin_sum = 0.0
    total_post_frames = 0

    with torch.no_grad():
        for idx, row in enumerate(df_test.itertuples(index=False), start=1):
            wav, sr = sf.read(ROOT_DIR / row.wav_path, dtype="float32", always_2d=False)
            assert sr == 16000
            inp = torch.from_numpy(_normalize_tensor_wav(wav)).unsqueeze(0).to(device)
            out = model(inp)
            z_np = out["z"].squeeze(0).cpu().numpy().astype(np.float16)
            logits_np = out["logits_main"].squeeze(0).cpu().numpy().astype(np.float64)

            ph = phone_by_utt[row.utterance_id]
            min_len = min(len(logits_np), len(ph))
            z_np = z_np[:min_len]
            logits_np = logits_np[:min_len]
            ph = ph[:min_len].astype(np.int32)

            hard_ids = logits_np.argmax(axis=-1).astype(np.int32)
            shifted = logits_np - logits_np.max(axis=-1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
            p_clip = np.clip(probs, 1e-12, 1.0)
            p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
            ent_sum += float(-np.sum(p_clip * np.log2(p_clip)))
            if num_clusters >= 2:
                sorted_p = np.sort(p_clip, axis=1)
                margin_sum += float(np.sum(sorted_p[:, -1] - sorted_p[:, -2]))
            else:
                margin_sum += float(min_len)
            total_post_frames += min_len

            cluster_seqs.append(hard_ids)
            phone_seqs.append(ph)
            frame_embs.append(z_np)
            test_speakers.append(row.speaker_id)
            test_utts.append(row.utterance_id)
            if not smoke_test and (idx % 250 == 0 or idx == len(df_test)):
                clear_device_cache(device)
                print(f"[Eval Phase2B] {idx}/{len(df_test)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        codebook_mat = F.normalize(model.prototypes.detach().float(), dim=-1).cpu().numpy().astype(np.float64)

    del model
    clear_device_cache(device)
    gc.collect()

    word_segs = _load_word_segments_for_utts(cluster_seqs, test_utts, test_speakers)
    n_splits = 2 if smoke_test else 5
    stage1_report = evaluate_stage1(
        cluster_sequences=cluster_seqs,
        phone_sequences=phone_seqs,
        speaker_ids=test_speakers,
        num_clusters=num_clusters,
        codebook_centroids=codebook_mat,
        posteriors=None,
        frame_embeddings=frame_embs,
        word_segments=word_segs,
        silence_label=0,
        phone_vocab=phone_vocab,
        frame_rate_hz=50.0,
        seed=SEED,
        n_probe_splits=n_splits,
        max_abx_triplets=1000,
    )
    stage1_report["gate1_zero_overlap"]["mean_posterior_entropy_bits"] = float(ent_sum / max(1, total_post_frames))
    stage1_report["gate1_zero_overlap"]["mean_top1_top2_margin"] = float(margin_sum / max(1, total_post_frames))

    # Targeted voiced/unvoiced minimal-pair collision tracking (G-K, CH-JH, SH-ZH)
    c_flat = np.concatenate(cluster_seqs)
    p_flat = np.concatenate(phone_seqs)
    vocab_idx = {p: i for i, p in enumerate(phone_vocab)}
    targeted_pairs: dict[str, float | None] = {}
    for pa, pb in (("G", "K"), ("CH", "JH"), ("SH", "ZH")):
        if pa in vocab_idx and pb in vocab_idx:
            ma = c_flat[p_flat == vocab_idx[pa]]
            mb = c_flat[p_flat == vocab_idx[pb]]
            if len(ma) > 0 and len(mb) > 0:
                ha = np.bincount(ma, minlength=num_clusters).astype(np.float64)
                hb = np.bincount(mb, minlength=num_clusters).astype(np.float64)
                ha /= ha.sum()
                hb /= hb.sum()
                targeted_pairs[f"{pa}-{pb}"] = round(float(np.minimum(ha, hb).sum()), 4)
            else:
                targeted_pairs[f"{pa}-{pb}"] = None

    name = run_name or checkpoint_path.stem
    if output_path is None:
        output_path = ROOT_DIR / "outputs" / "phase2b" / f"{name}_5gate_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "run_name": name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": int(ckpt_meta.get("step", 0)),
        "config": cfg,
        "device": device,
        "device_name": device_name,
        "smoke_test": bool(smoke_test),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "targeted_voicing_pair_collisions": targeted_pairs,
        "stage1_metrics": stage1_report,
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if not smoke_test:
        _print_delta_table(name, stage1_report, targeted_pairs)
    return result


def _print_delta_table(run_name: str, m: dict[str, Any], targeted_pairs: dict[str, float | None]) -> None:
    g2 = m["gate2_speaker_erasure"]
    g3 = m["gate3_phonetic_grouping"]
    g4 = m["gate4_codebook_health"]
    g5 = m["gate5_phonetic_disjointness_and_stability"]

    print("\n=== Phase 2B 5-Gate Comparison vs. Frozen HuBERT-L9 (K=200), Phase 2A & Oracle ===")
    print(
        f"{run_name:<26s} | Lin={g2['linear_probe_accuracy']*100:5.2f}% | "
        f"MLP={g2['mlp_probe_accuracy']*100:5.2f}% | EER={g2['verification_eer_pct']:5.2f}% | "
        f"PNMI={g3['pnmi']:.4f} | WCSR={g5['wrong_cell_shift_rate_overall']*100:5.2f}% | "
        f"WordSim={g5['across_speaker_word_dedup_edit_similarity']:.4f} | "
        f"Own={g5['unique_dominant_phone_ownership_rate']*100:5.1f}% | "
        f"Dedup={g4['deduplicated_bitrate_bps']:5.1f} bps | eRank={g4['effective_rank']:.2f}"
    )
    if GATE5_SB_PATH.exists() and PHASE1_SB_PATH.exists():
        p1 = {r["model"]: r for r in json.loads(PHASE1_SB_PATH.read_text(encoding="utf-8"))["models"]}
        g5_sb = {r["model"]: r["gate5"] for r in json.loads(GATE5_SB_PATH.read_text(encoding="utf-8"))["models"]}
        for ref in ("Oracle Phoneme Floor", "HuBERT-base L9 k-means (K=200)", "Phase 2A Spin Pilot (K=200)"):
            if ref in g5_sb:
                r5 = g5_sb[ref]
                if ref == "Phase 2A Spin Pilot (K=200)" and PHASE2A_PATH.exists():
                    p2 = json.loads(PHASE2A_PATH.read_text(encoding="utf-8"))["stage1_metrics"]
                    lin = p2["gate2_speaker_erasure"]["linear_probe_accuracy"] * 100.0
                    mlp = p2["gate2_speaker_erasure"]["mlp_probe_accuracy"] * 100.0
                    eer = p2["gate2_speaker_erasure"]["verification_eer_pct"]
                    pnmi = p2["gate3_phonetic_grouping"]["pnmi"]
                    dedup = p2["gate4_codebook_health"]["deduplicated_bitrate_bps"]
                    er = p2["gate4_codebook_health"]["effective_rank"]
                elif ref in p1:
                    lin = p1[ref]["linear_probe_pct"]
                    mlp = p1[ref]["mlp_probe_pct"]
                    eer = p1[ref]["verification_eer_pct"]
                    pnmi = p1[ref]["pnmi"]
                    dedup = p1[ref]["dedup_bitrate_bps"]
                    er = p1[ref]["effective_rank"] or 0.0
                else:
                    continue
                print(
                    f"{ref:<26s} | Lin={lin:5.2f}% | MLP={mlp:5.2f}% | EER={eer:5.2f}% | "
                    f"PNMI={pnmi:.4f} | WCSR={r5['wrong_cell_shift_rate_overall']*100:5.2f}% | "
                    f"WordSim={r5['across_speaker_word_dedup_edit_similarity']:.4f} | "
                    f"Own={r5['unique_dominant_phone_ownership_rate']*100:5.1f}% | "
                    f"Dedup={dedup:5.1f} bps | eRank={er:.2f}"
                )
    print("Targeted Voicing Collisions (G-K, CH-JH, SH-ZH):", targeted_pairs)
    print("Top-3 Worst Colliding Pairs:", g5["worst_colliding_phone_pairs"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2B checkpoint across all 5 Gates")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        run_name=args.run_name,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
