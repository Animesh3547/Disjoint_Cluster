# Phase 0 (Part B) — Data Ingestion, 50 Hz Alignment & Split Audit Log

- **Date:** 2026-12-15
- **Pipeline Script:** `src/prepare_phase0_data.py` (runtime: `44.49 s`, `seed=42`)
- **Interpreter:** `.venv\Scripts\python.exe` (Python 3.10.8, zero `ffmpeg` dependency via `soundfile`)

## 1. LibriSpeech `dev-clean` Ingestion & 50 Hz Alignment Summary
- **Source:** `gilkeyio/librispeech-alignments` (`data/dev_clean-00000-of-00001.parquet`)
- **Total Speakers:** `40` (`20 M` / `20 F`)
- **Total Utterances:** `2,703` raw rows -> `2,703` ingested (`0` dropped)
- **Total Duration:** `5.3878 hours` (`19,396.121 s`)
- **Format Standardization:** 100% 16 kHz, 16-bit PCM, mono WAV (`data/processed/librispeech_dev_clean_16k/`)
- **50 Hz Frame-Grid Formula:** `n_frames = floor((n_samples - 400) / 320) + 1`, with frame `i` centered at `t_i = (i * 320 + 200) / 16000.0` seconds.
- **Aligned Frame Coverage:** `968,057` total 20 ms frames (`806,709` speech frames = `83.33%`, `161,348` `SIL` frames = `16.67%`).
- **Phoneme Vocabularies:** `41` base ARPAbet classes (`SIL`, `SPN`, + 39 stress-stripped phones) and `70` raw stress-marked classes.

## 2. Dual Speaker-Disjoint Split Verification (`configs/phase0_split_manifest.json`)
- **View A (`pretrained_unseen_40`):** `40` unseen test speakers (`20 M` / `20 F`), `2,703` utterances (`5.3878 hours`), uniform speaker-probe chance floor `2.50%` (`0.025`).
- **View B (`local_kmeans_disjoint_16_24`, `seed=42`, sex-stratified):**
  - `fit`: `16` speakers (`8 M` / `8 F`), `1,119` utterances (`2.1534 hours`)
  - `unseen_test`: `24` speakers (`12 M` / `12 F`), `1,584` utterances (`3.2344 hours`), uniform speaker-probe chance floor `4.17%` (`0.041667`)
  - **Speaker Overlap:** `set(fit) ∩ set(unseen_test) = ∅` (`0` overlapping speakers verified).

## 3. MRT Folder Audit (`data/raw/mrt/`)
- **Status:** `awaiting_raw_files` (`0` WAV files present in `data/raw/mrt/`).

## 4. Real-Data Oracle Smoke Check (`View B` 24 Unseen Speakers, 1,584 Utterances, 581,160 Frames)
Using ground-truth base-phoneme IDs (`K = 41`) directly as cluster assignments in `src/eval_stage1.py`:
- **Gate 1 (Zero Overlap):** `zero_overlap_verified = True`, `overlap_rate = 0.0`
- **Gate 3 (Phonetic Grouping):** `PNMI = 1.0`, `AMI = 1.0`, `ARI = 1.0`, `Phone Purity = 1.0`, `Cluster Purity = 1.0`, `Within-Speaker ABX = 0.0`, `Across-Speaker ABX = 0.0`
- **Gate 2 (Phoneme-Only Speaker-Probe Baseline):**
  - `uniform_chance_floor`: `4.17%` (`0.041667`)
  - `linear_probe_accuracy`: `18.43%` (`0.184343`, selectivity `+14.20%` over random control `4.23%`)
  - `mlp_probe_accuracy`: `16.10%` (`0.160985`, `Δ_NL-L = -2.34%`)
  - `verification_eer`: `48.37%` (`0.483651`)
  - `normalized_conditional_speaker_entropy`: `0.9943`
- **Gate 4 (Codebook Health & Bitrate):** `active_utilization = 100.0%` (`41/41`), `normalized_perplexity = 0.6710`, `raw_bitrate = 267.88 bps`, `deduplicated_bitrate = 56.76 bps` (`10.59 tokens/s`).

## 5. Verification (`pytest -v`)
Command: `.venv\Scripts\python.exe -m pytest -v`
Result: **9 passed, 1 warning in 25.24s** (`tests/test_eval_stage1.py`: 6/6 passed; `tests/test_phase0_data.py`: 3/3 passed).
