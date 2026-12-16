# Workstation Proof Packet — Phase 1 Baselines vs. Phase 2A Spin Pilot

- **Evaluation Set:** `LibriSpeech dev-clean` `View B` `unseen_test` (`24` unseen speakers, `1,584` utterances; uniform chance floor `4.17%`)
- **Device:** `xpu` (`Intel(R) Arc(TM) 130T GPU (8GB)`)

## 1. Full Phase 1 vs. Phase 2A Side-by-Side Scoreboard

| Model | K | Hz | G1 | Lin % | MLP % | ΔNL-L % | EER % | Norm H(S\|C) | PNMI | Ph Pur | Cl Pur | AMI | ARI | ABX-W % | ABX-A % | ΔABX % | Util % | Norm PPL | eRank | Raw bps | Dedup bps |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle Phoneme Floor | 41 | 50.0 | True | 18.43 | 16.10 | -2.34 | 48.37 | 0.9943 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.00 | +0.00 | 100.00 | 0.6710 | — | 267.9 | 56.8 |
| EnCodec 24 kHz RVQ-1 | 1024 | 75.0 | True | 98.61 | 95.14 | -3.47 | 22.78 | 0.8741 | 0.2384 | 0.0967 | 0.3079 | 0.1791 | 0.1026 | 32.15 | 38.40 | +6.25 | 86.72 | 0.2027 | 18.39 | 750.0 | 601.5 |
| Kyutai Mimi L1 | 2048 | 12.5 | True | 62.56 | 41.54 | -21.02 | 37.67 | 0.9048 | 0.7088 | 0.0623 | 0.6782 | 0.4369 | 0.0299 | 46.55 | 45.70 | -0.85 | 80.52 | 0.4919 | 188.02 | 137.5 | 128.9 |
| HuBERT-base L9 k-means (K=100) | 100 | 50.0 | True | 72.79 | 69.82 | -2.97 | 42.08 | 0.9824 | 0.5533 | 0.2487 | 0.5667 | 0.4677 | 0.1296 | 20.25 | 21.00 | +0.75 | 100.00 | 0.9193 | 72.91 | 332.2 | 171.2 |
| HuBERT-base L9 k-means (K=200) | 200 | 50.0 | True | 81.94 | 70.96 | -10.98 | 39.49 | 0.9733 | 0.6351 | 0.1794 | 0.6472 | 0.4935 | 0.0956 | 23.70 | 23.10 | -0.60 | 100.00 | 0.9086 | 133.17 | 382.2 | 208.6 |
| HuBERT-base L9 k-means (K=500) | 500 | 50.0 | True | 86.30 | 68.18 | -18.12 | 35.78 | 0.9543 | 0.6964 | 0.1071 | 0.6997 | 0.4898 | 0.0507 | 29.80 | 29.75 | -0.05 | 100.00 | 0.8683 | 286.82 | 448.3 | 259.4 |
| WavLM-base+ L11 k-means (K=100) | 100 | 50.0 | True | 56.38 | 51.39 | -4.99 | 44.48 | 0.9884 | 0.5584 | 0.2421 | 0.5659 | 0.4718 | 0.1435 | 20.75 | 21.50 | +0.75 | 100.00 | 0.9214 | 74.82 | 332.2 | 177.3 |
| WavLM-base+ L11 k-means (K=200) | 200 | 50.0 | True | 70.14 | 58.71 | -11.43 | 43.03 | 0.9800 | 0.6357 | 0.1812 | 0.6421 | 0.4934 | 0.0967 | 24.90 | 23.05 | -1.85 | 100.00 | 0.9170 | 144.53 | 382.2 | 215.3 |
| WavLM-base+ L11 k-means (K=500) | 500 | 50.0 | True | 79.55 | 60.42 | -19.13 | 40.81 | 0.9618 | 0.7036 | 0.1034 | 0.7014 | 0.4925 | 0.0492 | 30.40 | 29.85 | -0.55 | 100.00 | 0.9093 | 306.42 | 448.3 | 279.7 |
| Phase 2A Spin Pilot (K=200) | 200 | 50.0 | True | 62.88 | 52.84 | -10.04 | 46.93 | 0.9884 | 0.6352 | 0.1445 | 0.6397 | 0.4889 | 0.0807 | 21.75 | 20.80 | -0.95 | 100.00 | 0.9859 | 164.45 | 382.2 | 271.9 |

## 2. Exact Phase 2A Deltas vs. Frozen HuBERT-L9 (`K=200`) & Oracle Floor

- **Linear Speaker Probe:** `62.88%` vs. HuBERT-L9 K=200 `81.94%` (**-19.06 pp**; Oracle floor `18.43%`)
- **MLP Speaker Probe:** `52.84%` vs. HuBERT-L9 K=200 `70.96%` (**-18.12 pp**; Oracle floor `16.10%`)
- **Verification EER:** `46.93%` vs. HuBERT-L9 K=200 `39.49%` (**+7.44 pp**; `50%` = complete erasure)
- **PNMI:** `0.6352` vs. HuBERT-L9 K=200 `0.6351` (**+0.0001**)
- **Across-Speaker ABX / Drift Gap:** `20.80%` (gap `-0.95 pp`) vs. HuBERT-L9 K=200 `23.10%` (gap `-0.60 pp`)
- **Codebook Health:** Active Util `100.00%`, Norm PPL `0.9859`, Effective Rank `164.45`, Gate 1 posterior entropy `1.7073 bits`, top1-top2 margin `0.5671`.

## 3. Measured Intel Arc 130T (`xpu`) Telemetry

- **Total Parameters:** `94,685,568` | **Trainable Parameters:** `14,489,600` (`15.3%`: Layers 10–11 + 256-D head + K=200 prototypes)
- **Smoke Test (8-clip batch, 30 steps):** loss `5.0347` → `0.7719`, util `100.0%`, `1.745 s/step`, peak `1703.67 MB`
- **Pilot Training:** `352/1500` steps (`batch_size=4`), `2100.37 s` total (`5.967 s/step`), peak device memory `1399.2 MB`, loss `3.8101` → `0.8234`.

## 4. Projected Workstation Scaling Plan (Phase 3 — VCTK + MRT Parallel Rhyme-Anchored Training)

- On this laptop's Intel Arc 130T (`batch_size=4`), throughput was `5.967 s/step` (`~603 steps/hour`).
- On a college HP workstation Ada-generation GPU (e.g., RTX 4000/4500/5000 Ada or RTX 4070–4090 with `bf16`/`fp16` Tensor Cores and `batch_size=32–64`), batched HuBERT forward/backward yields an estimated **10–20× speedup**, enabling full 10k–20k step runs across VCTK (~44 hours, 108 speakers) + MRT rhyming minimal pairs within **1–2 hours**.
- **Go / No-Go Gate for Phase 3:** Proceed to full VCTK + MRT parallel training once raw MRT WAVs are staged in `data/raw/mrt/` and MFA/VCTK ingestion runs on the workstation.

## 5. Gate 5: High-D Phonetic Disjointness, Repetition Stability & Ownership

| Model | WCSR % | Macro WCSR % | Mean Coll. | Max Coll. | Cross-Spk Sil | Within Mode | Across Mode | Ph Dedup Sim | Word Dedup Sim | Unique Own % | Exclusivity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle Phoneme Floor | 0.00 | 0.00 | 0.0000 | 0.0000 | — | 1.0000 | 1.0000 | 1.0000 | 0.9858 | 100.0 | 1.0000 |
| EnCodec 24 kHz RVQ-1 | 79.66 | 89.33 | 0.3760 | 0.8680 | — | 0.2117 | 0.1288 | 0.0370 | 0.0525 | 12.5 | 0.1346 |
| Kyutai Mimi L1 | 38.12 | 41.80 | 0.0457 | 0.3260 | — | 0.1554 | 0.1180 | 0.0515 | 0.2934 | 100.0 | 0.7220 |
| HuBERT-base L9 k-means (K=100) | 50.77 | 63.66 | 0.1467 | 0.6839 | 0.0273 | 0.4641 | 0.4311 | 0.2682 | 0.5209 | 65.0 | 0.4733 |
| HuBERT-base L9 k-means (K=200) | 41.17 | 51.02 | 0.1041 | 0.6787 | 0.0273 | 0.3958 | 0.3754 | 0.2153 | 0.5070 | 77.5 | 0.6546 |
| HuBERT-base L9 k-means (K=500) | 34.80 | 41.58 | 0.0701 | 0.5888 | 0.0273 | 0.2877 | 0.2561 | 0.1396 | 0.4735 | 95.0 | 0.8026 |
| WavLM-base+ L11 k-means (K=100) | 50.48 | 61.49 | 0.1449 | 0.8101 | 0.0248 | 0.4546 | 0.4379 | 0.2590 | 0.5324 | 65.0 | 0.5078 |
| WavLM-base+ L11 k-means (K=200) | 41.55 | 50.24 | 0.1045 | 0.6815 | 0.0248 | 0.3696 | 0.3420 | 0.2103 | 0.5255 | 82.5 | 0.6900 |
| WavLM-base+ L11 k-means (K=500) | 34.56 | 41.65 | 0.0697 | 0.6304 | 0.0248 | 0.2822 | 0.2460 | 0.1334 | 0.4777 | 100.0 | 0.8282 |
| Phase 2A Spin Pilot (K=200) | 42.07 | 53.47 | 0.0957 | 0.6740 | 0.0211 | 0.3497 | 0.3262 | 0.2491 | 0.5430 | 80.0 | 0.6471 |

### Phase 2A Spin Pilot (`K=200`) vs. Frozen HuBERT-L9 (`K=200`) — Gate 5 Deltas & Worst Collisions

- **Wrong-Cell Shift Rate (Overall / Macro):** `42.07% / 53.47%` vs. `41.17% / 51.02%` (**+0.90 pp / +2.45 pp**)
- **Inter-Phoneme Collision (Mean / Max):** `0.0957 / 0.6740` vs. `0.1041 / 0.6787` (**-0.0084 / -0.0047**)
- **Cross-Speaker Phonetic Silhouette:** `0.0211` vs. `0.0273` (**-0.0062**)
- **Within / Across Mode Agreement:** `0.3497 / 0.3262` vs. `0.3958 / 0.3754` (**-0.0461 / -0.0492**)
- **Phoneme / Repeated-Word Dedup Edit Similarity (`2116` words):** `0.2491 / 0.5430` vs. `0.2153 / 0.5070` (**+0.0338 / +0.0360**)
- **Unique Dominant Phone Ownership / Exclusivity:** `80.0% / 0.6471` vs. `77.5% / 0.6546` (**+2.5 pp / -0.0075**)
- **Top-3 Worst Colliding Phoneme Pairs (Frozen HuBERT-L9 K=200):** `CH–JH` (0.6787), `SH–ZH` (0.6696), `ER–R` (0.5681)
- **Top-3 Worst Colliding Phoneme Pairs (Phase 2A Spin Pilot K=200):** `G–K` (0.6740), `CH–JH` (0.6324), `SH–ZH` (0.6085)
