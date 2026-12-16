# Workstation Proof Packet — Phase 1 Baselines, Phase 2A Pilot & Phase 2B Cloud Scaling

- **Evaluation Set:** `LibriSpeech dev-clean` `View B` `unseen_test` (`24` unseen speakers, `1,584` utterances; uniform chance floor `4.17%`)
- **Cloud Training Set (Phase 2B):** `LibriSpeech train-clean-100` (`236` train speakers / `26,829` utts, `15` held-out val speakers / `1,710` utts; `0` overlap with `dev-clean`)

## 1. Complete Phase 1 → Phase 2A → Phase 2B (`step 2500` & `step 5000`) 5-Gate Scoreboard

| Model | K | Hz | G1 | Lin % | MLP % | EER % | PNMI | ABX-A % | WCSR % | WordSim | Own % | ms/tok | Dedup bps | eRank |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle Phoneme Floor** | 41 | 50.0 | True | 18.43 | 16.10 | 48.37 | 1.0000 | 0.00 | 0.00 | 0.9858 | 100.0 | 94.39 | 56.8 | — |
| **EnCodec 24 kHz RVQ-1** | 1024 | 75.0 | True | 98.61 | 95.14 | 22.78 | 0.2384 | 38.40 | 79.66 | 0.0525 | 12.5 | 16.63 | 601.5 | 18.39 |
| **Kyutai Mimi L1** | 2048 | 12.5 | True | 62.56 | 41.54 | 37.67 | 0.7088 | 45.70 | 38.12 | 0.2934 | 100.0 | 85.37 | 128.9 | 188.02 |
| **HuBERT-base L9 k-means (`K=100`)** | 100 | 50.0 | True | 72.79 | 69.82 | 42.08 | 0.5533 | 21.00 | 50.77 | 0.5209 | 65.0 | 38.82 | 171.2 | 72.91 |
| **HuBERT-base L9 k-means (`K=200`)** | 200 | 50.0 | True | 81.94 | 70.96 | 39.49 | 0.6351 | 23.10 | 41.17 | 0.5070 | 77.5 | 36.65 | 208.6 | 133.17 |
| **HuBERT-base L9 k-means (`K=500`)** | 500 | 50.0 | True | 86.30 | 68.18 | 35.78 | 0.6964 | 29.75 | 34.80 | 0.4735 | 95.0 | 34.56 | 259.4 | 286.82 |
| **WavLM-base+ L11 k-means (`K=100`)** | 100 | 50.0 | True | 56.38 | 51.39 | 44.48 | 0.5584 | 21.50 | 50.48 | 0.5324 | 65.0 | 37.49 | 177.3 | 74.82 |
| **WavLM-base+ L11 k-means (`K=200`)** | 200 | 50.0 | True | 70.14 | 58.71 | 43.03 | 0.6357 | 23.05 | 41.55 | 0.5255 | 82.5 | 35.50 | 215.3 | 144.53 |
| **WavLM-base+ L11 k-means (`K=500`)** | 500 | 50.0 | True | 79.55 | 60.42 | 40.81 | 0.7036 | 29.85 | 34.56 | 0.4777 | 100.0 | 32.05 | 279.7 | 306.42 |
| **Phase 2A Spin Pilot (`352 steps`)** | 200 | 50.0 | True | 62.88 | 52.84 | 46.93 | 0.6352 | 20.80 | 42.07 | 0.5430 | 80.0 | 28.12 | 271.9 | 164.45 |
| **Phase 2B (`step 2500`)** | 200 | 50.0 | True | 51.96 | 41.98 | 47.99 | 0.6085 | 20.30 | 48.71 | 0.5513 | 85.0 | 25.94 | 294.7 | 128.21 |
| **Phase 2B Best (`step 5000`)** | 200 | 50.0 | True | **48.11** | **39.27** | **48.19** | 0.6085 | 20.85 | 49.03 | **0.5568** | **85.0** | 25.74 | 297.0 | 124.82 |

## 2. Token Flicker & 5-Family Articulatory Collision Breakdown (`Phase 2B Best`)

### 2.1 Token Duration & Flicker Progression (`K=200`, `log2(200) = 7.6439 bits/token`)
- **Oracle Phoneme Floor (`K=41`):** `10.59 tokens/s` → **`94.39 ms/token`** (`56.76 bps`)
- **Frozen HuBERT-L9 (`K=200`):** `27.29 tokens/s` → **`36.65 ms/token`** (`208.58 bps`)
- **Phase 2A Pilot (`352 steps`):** `35.56 tokens/s` → **`28.12 ms/token`** (`271.85 bps`)
- **Phase 2B (`step 2500`):** `38.55 tokens/s` → **`25.94 ms/token`** (`294.68 bps`)
- **Phase 2B Best (`step 5000`):** `38.85 tokens/s` → **`25.74 ms/token`** (`296.96 bps`)

### 2.2 Articulatory Family Collisions (`outputs/phase2b/phase2b_pitch_diagnostics.json`)
`phase2b_ls100_best_5gate_results.json` achieves `mean_inter_phoneme_collision = 0.1000` and `max_inter_phoneme_collision = 0.7672`, persisting 5 distinct pairwise overlaps (top-3 overall + targeted voicing contrasts):

| Articulatory Family | Phase 2B Best Observed Pairs (1,584 utts) | Frozen HuBERT-L9 `K=200` Full Reference (Mean / Max / Worst) | Diagnostic Interpretation |
| :--- | :--- | :--- | :--- |
| **Stops** | `G–K = 0.3328` | `0.2795 / 0.5296` (`K–G`) | `< 350 Hz` voicing-safe perturbation cut `G–K` collision sharply vs. Phase 2A (`0.6740`). |
| **Fricatives** | `F–TH = 0.7672`, `SH–ZH = 0.7556` | `0.1322 / 0.6696` (`SH–ZH`) | High-frequency place/voicing friction remains the #1 bottleneck for Phase 3. |
| **Affricates** | `CH–JH = 0.6672` | `0.6787 / 0.6787` (`CH–JH`) | Unchanged (~`0.67`); requires explicit phonetic/minimal-pair contrast in Phase 3. |
| **Nasals/Liquids** | Not persisted (`<= 0.7131` bound) | `0.0972 / 0.3121` (`M–N`) | Not among top-3 colliding pairs; full 40×40 dump deferred to Phase 3 evaluator. |
| **Vowels** | `AA–AO = 0.7131` | `0.1440 / 0.4701` (`AE–EH`) | Low-back vowel merger ranks #3 overall under unsupervised clustering. |

## 3. Hardware Telemetry: Cloud `1x Tesla T4` vs. Local Laptop `Arc 130T`
- **Cloud Phase 2B (`1x Tesla T4`, `fp16` backbone + `fp32` Sinkhorn/logits):** `5,000` steps (`batch_size=16`), `2,050.29 s` (`34.2 min`, `0.41 s/step`), peak VRAM **`1,842.68 MB`**, **`0` `GradScaler` skips**, `loss 12.7584 → 3.7710` (train) / `3.8085` (val `@5000`, `overfit_gap = +0.0375`).
- **Local Laptop (`Intel Arc 130T 8GB` `xpu`):** Phase 2A pilot ran at `5.967 s/step` (`batch_size=4`, `~14.5×` slower per step than T4), and single-checkpoint 1,584-utterance local 5-Gate evaluation takes `14–18 min`.

## 4. Bounded Workstation Compute Request (~3–4 Hours on College HP Ada GPU)
Phase 2B proves unsupervised Spin on `train-clean-100` drives unseen-speaker EER to **`48.19%`** (matching the Oracle floor `48.37%`) and cuts MLP speaker leakage by **`-31.69 pp`**, while surfacing exact remaining phonetic bottlenecks (`PNMI = 0.6085`, `25.74 ms/token`, `F–TH / SH–ZH / CH–JH`). We request **~3–4 hours** on the college HP workstation's Ada-generation GPU to execute the **Phase 3 4-Way Controlled Ablation (`Runs A–D`)**:
- **Run A:** Frozen `HuBERT-L9` (`K=200`) baseline reference.
- **Run B:** Phase 2B unsupervised Spin-only (`train-clean-100` / VCTK audio without parallel speaker pairing).
- **Run C:** VCTK parallel cross-speaker contrastive alignment (same sentence spoken by different speakers).
- **Run D:** VCTK parallel + MRT minimal-pair rhyme-anchored contrastive + duration/temporal regularization (targeting `F–TH`, `SH–ZH`, `CH–JH`, `G–K`, and `ms/token` stability).

## 5. Phase 3A Data Readiness Checklist
- [ ] `data/raw/mrt/`: **`0` files present** (`status: awaiting_raw_files` — stage NIST/NTIA MRT WAVs before running Phase 3A ingestion).
- [ ] `data/raw/vctk/`: **`0` files present** (`status: awaiting_raw_files` — stage CSTR VCTK Corpus v0.92 before running Phase 3A ingestion, excluding `p315`).
- [x] `data/raw/librispeech/`: `dev_clean-00000-of-00001.parquet` (`2,703` utterances, `40` speakers) ingested and locked in `configs/phase0_split_manifest.json`.
- [x] Diagnostic Figures Ready: `outputs/phase2b/figures/fig7_phase2b_training_curves.png`, `fig8_phase2b_frontier_progression.png`, `fig9_phase2b_before_vs_after_pca_tsne.png`.
