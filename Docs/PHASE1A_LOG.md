# Phase 1 (Part A) — Frozen Baseline Audit Log

- **Evaluation Split:** `View B` `unseen_test` (`24` unseen speakers, `1,584` utterances; uniform chance floor `4.17%`)
- **HuBERT-base L9 Device & Runtime:** `xpu` (`Intel(R) Arc(TM) 130T GPU (8GB)`), fit extract `502.91s`, test extract `996.84s`, total (with K=100/200/500 k-means + eval) `5993.42s`
- **EnCodec 24 kHz RVQ-1 Device & Runtime:** `xpu` (`Intel(R) Arc(TM) 130T GPU (8GB)`), test extract `3937.6s`, total `4006.73s`

## 1. Side-by-Side 4-Gate Scoreboard

| Model | K | Hz | G1 Disjoint | Lin Spk % | MLP Spk % | ΔNL-L % | Lin Sel % | MLP Sel % | EER % | Norm H(S\|C) | PNMI | Ph Pur | Cl Pur | AMI | ARI | ABX-W % | ABX-A % | ΔABX % | Util % | Norm PPL | eRank | Raw bps | Dedup bps |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle Phoneme Floor | 41 | 50 | True | 18.43 | 16.10 | -2.34 | +14.20 | +11.87 | 48.37 | 0.9943 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.00 | +0.00 | 100.00 | 0.6710 | — | 267.9 | 56.8 |
| EnCodec 24 kHz RVQ-1 | 1024 | 75 | True | 98.61 | 95.14 | -3.47 | +94.26 | +90.34 | 22.78 | 0.8741 | 0.2384 | 0.0967 | 0.3079 | 0.1791 | 0.1026 | 32.15 | 38.40 | +6.25 | 86.72 | 0.2027 | 18.39 | 750.0 | 601.5 |
| HuBERT-base L9 k-means (K=100) | 100 | 50 | True | 72.79 | 69.82 | -2.97 | +69.51 | +65.21 | 42.08 | 0.9824 | 0.5533 | 0.2487 | 0.5667 | 0.4677 | 0.1296 | 20.25 | 21.00 | +0.75 | 100.00 | 0.9193 | 72.91 | 332.2 | 171.2 |
| HuBERT-base L9 k-means (K=200) | 200 | 50 | True | 81.94 | 70.96 | -10.98 | +77.46 | +65.91 | 39.49 | 0.9733 | 0.6351 | 0.1794 | 0.6472 | 0.4935 | 0.0956 | 23.70 | 23.10 | -0.60 | 100.00 | 0.9086 | 133.17 | 382.2 | 208.6 |
| HuBERT-base L9 k-means (K=500) | 500 | 50 | True | 86.30 | 68.18 | -18.12 | +80.81 | +63.19 | 35.78 | 0.9543 | 0.6964 | 0.1071 | 0.6997 | 0.4898 | 0.0507 | 29.80 | 29.75 | -0.05 | 100.00 | 0.8683 | 286.82 | 448.3 | 259.4 |

## 2. Factual Delta Summary vs. Oracle Phoneme Floor

- **Oracle Phoneme Floor (`K=41`):** Linear speaker probe = `18.43%`, MLP = `16.10%`, EER = `48.37%`, PNMI = `1.0000`.
- **EnCodec 24 kHz RVQ-1 (`K=1024`, 75 Hz):** Leaks `+80.18` percentage points (linear) and `+79.04` pp (MLP) above the Oracle text-passage floor, with PNMI `0.2384` (`-0.7616` vs. Oracle) and verification EER `22.78%`.
- **HuBERT-base L9 k-means (`K=100, 200, 500`):** Highest speaker leakage occurs at `HuBERT-base L9 k-means (K=200)` (`70.96%` MLP, `+54.86` pp above Oracle), while best phonetic purity occurs at `HuBERT-base L9 k-means (K=500)` (PNMI `0.6964`, `-0.3036` vs. Oracle).
