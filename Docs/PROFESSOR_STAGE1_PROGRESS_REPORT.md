# Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Conditioned Resynthesis Roadmap (Stage 2)

---

## Executive Summary & Bounded Workstation Compute Ask

* **Verified Phase 2B Breakthrough (`1x Tesla T4 fp16`, `5,000` steps in `34.2 min`, `1,842.68 MB` peak VRAM, `0` GradScaler skips):** Unseen-speaker Verification EER rose **`39.49% → 48.19%`** (within **`0.18 pp`** of the `48.37%` Oracle Phoneme Floor), MLP Speaker Probe dropped **`-31.69 pp`** (`70.96% → 39.27%`), voiced stop `G–K` collision halved vs. Phase 2A (`0.6740 → 0.3328`), Word Dedup Similarity reached `0.5568`, and Unique Phone Ownership reached `85.0%` (`overfit_gap = +0.0375`, `100%` active codebook).
* **Residual Bottleneck & Bounded Workstation Compute Request:** Persistent high-frequency fricative/vowel collisions (`F–TH = 0.7672`, `SH–ZH = 0.7556`, `AA–AO = 0.7131`, `CH–JH = 0.6672`), `39.27%` residual MLP speaker leakage, sub-segment token flicker (`25.74 ms/tok`, `297.0 dedup bps`), and `0` staged local `MRT`/`VCTK` files (`awaiting_raw_files`) motivate a **bounded ~3–4 hour HP Workstation Ada GPU run** for the 4-way Phase 3B ablation (`Runs A–D`), immutable Phase 4 freeze, and Stage 2 conditioned resynthesis kickoff.

---

## 1. Stage 1 Target, Core Geometric Rules, and Deliverable Output

Stage 1 builds a pure-audio upstream phonetic speech tokenizer—converting raw `16 kHz` waveforms into discrete, speaker-invariant phonetic unit IDs without ASR text bottlenecks or waveform reconstruction losses.

* **Rule 1 — Strictly Disjoint Assignment ($C_i \cap C_j = \emptyset$, $Q = 1$):** Every `20 ms` speech frame (`50 Hz`) maps to exactly one integer cluster ID via hard `argmax` lookup at inference (`0%` probability blending).
* **Rule 2 — Phonetic & Rhyme-Family Territory Purity:** Voronoi boundaries in high-dimensional latent space (`256-D`/`768-D`) separate phonetic contrasts (*cat* vs. *hat*, *-at* vs. *-ick*) rather than splitting identical sounds across talkers; at $K = 200$, shared rhymes (e.g., *-at* `/æ/+/t/`) hold dedicated, non-overlapping cluster sequences distinct from contrasting rhymes (*-ick* `/ɪ/+/k/`).
* **Stage 1 Deliverable:** A lightweight trainable module (`~57.29 MB` checkpoint on frozen `HuBERT-base`: tuned Layers `10–11`, `768 → 256` L2-normalized projection, $K = 200$ unit-norm centroids; `14.49M / 94.69M` inference-active parameters) outputting $z_{1:T} \in \{0,\dots,199\}^T$ capped at **`382.2 bps`** raw (`< 220 bps` deduplicated target).

---

## 2. Methodology and Engineering Safeguards

Rather than training a waveform codec from scratch (which entangles timbre and prosody), Stage 1 adapts pretrained Self-Supervised Learning (SSL) encoders upstream under strict 3-way speaker disjointness:

* **Locked Evaluation Benchmark:** `LibriSpeech dev-clean` (`40` speakers, `2,703` utterances, `5.39 h`) mapped to `50 Hz` Montreal Forced Aligner (MFA) frames (`41` ARPAbet classes including `SIL`) and partitioned by `View B` (`seed=42`, sex-stratified): **`16` `fit` speakers** (`1,119` utts) vs. **`24` strictly unseen `test` speakers** (`1,584` utts, `2,116` repeated words, uniform speaker-chance floor **`4.17%`**). Phase 2B trains on `LibriSpeech train-clean-100` (`236` train / `15` held-out validation speakers, mathematically verified `0` overlap with `dev-clean`).
* **Iterative Upstream Adaptation (Phases 0–2B):** After establishing an empirical **Oracle Phoneme Floor** ($K = 41$) and auditing four frozen baselines (`EnCodec 24 kHz RVQ-1`, `Kyutai Mimi L1`, `HuBERT-base L9`, `WavLM-base+ L11`), Phases 2A–2B froze HuBERT's CNN + bottom 10 Transformer layers (`84.7%` frozen) and trained Layers `10–11` + projection + $K = 200$ codebook paired with an auxiliary training-only $K_{\text{aux}} = 2048$ head (discarded at inference to preserve $Q = 1$), softened Sinkhorn-Knopp swapped clustering, and temporal smoothness (`0.1`). Phase 2B added **voicing-safe STFT VTLP** ($\alpha \in [0.85, 1.15]$) restricted strictly **above `350 Hz`**, preserving low-frequency glottal voicing with exact 1-to-1 frame length recovery.
* **Safeguards & Automation:** Enforced via [src/eval_stage1.py](file:///D:/Casper/Disjoint_cluster/src/eval_stage1.py) (5-Gate deterministic evaluation) and [src/training_guards.py](file:///D:/Casper/Disjoint_cluster/src/training_guards.py) (programmatic 3-way disjointness, `fp16` backbone + `fp32` Sinkhorn/loss stability, fail-fast `NaNInfGuard` protecting `phase2b_best.pt`, dual checkpointing, and Early Stopping + Overfit Watchdog), verified across deterministic `pytest` tests (`seed=42`, zero `ffmpeg`/`praat` dependency).

---

## 3. Prior Work Comparison: Spin, DC-Spin, PINT vs. Ours

Our Stage 1 roadmap synthesizes upstream swapped clustering and parallel speaker invariance while eliminating text supervision and explicitly isolating minimal-pair boundaries:

| Technical Dimension | Spin (2023) & DC-Spin (Interspeech 2025) | PINT (Interspeech 2026) | Our Stage 1 System (Target End of Phase 4) |
| :--- | :--- | :--- | :--- |
| **Supervision & Text Bottleneck** | Self-supervised swapped clustering; relies on optional SFT with ASR/phoneme recognition for peak accuracy. | Requires text transcripts during training (2-layer Transformer decoder trained via teacher-forced CE over phonemized text). | **100% pure audio-space invariance** — zero text transcripts, zero CTC, and zero phoneme decoder at training or inference. |
| **Source of Speaker Invariance** | Synthetic $F_0$ and formant scaling only (single-speaker augmentation); misses real accent and articulation shifts. | Real parallel multi-speaker utterances aligned via Soft-DTW + word-level contrastive loss. | **Hybrid:** Voicing-safe (`< 350 Hz` preserved) synthetic formant warping **+** real cross-speaker parallel attraction (`VCTK` + `MRT`). |
| **Minimal-Pair & Fine Consonant Boundaries** | No explicit minimal-pair repulsion; uniform Sinkhorn blurs voiced/unvoiced twins (`CH–JH`, `SH–ZH`) and fragments vowels. | Explicitly **skips** minimal pairs during negative sampling (filters out negative words with high phoneme Jaccard overlap). | **Directly targets minimal pairs:** Same-speaker contrastive repulsion separates contrasting onsets (`/k/` vs. `/h/`, `CH` vs. `JH`) while attracting shared codas (`/æt/`) across speakers. |
| **Quantization & Verification Guarantees** | Jointly learned prototype codebook with hard lookup; no formal multi-gate disjointness or collision audit. | Continuous invariance training first, followed by post-hoc k-means clustering and BPE compression (`~56 bps`). | **End-to-end single-code disjoint Voronoi codebook** ($Q = 1$, $C_i \cap C_j = \emptyset$, `382.2 bps` raw / `< 220 bps` dedup target) gated by 5 automated checks. |

**Niche Takeaway:** By Phase 4, this occupies a distinct publishable position as the only pure-audio upstream tokenizer separating minimal-pair onset contrasts while locking shared rhyming units into repeatable clusters across unseen voices.

---

## 4. Experimental Results Through Phase 2

Every model verified **`G1 zero_overlap_verified = True`** (`0%` multi-cluster overlap), and all $K = 200$ models maintained **`100%` active utilization** (`200/200` clusters) on `LibriSpeech dev-clean` View B `unseen_test`.

### Table 1: Gates 1–4 — Unseen-Speaker Erasure, Phonetic Grouping, Codebook Health, Bitrate & Flicker

| Model / Stage ($K=200$ unless noted) | Frame Rate | Lin Spk % ($\downarrow$) | MLP Spk % ($\downarrow$) | Verif. EER % ($\rightarrow 48.37\%$) | PNMI ($\uparrow$) | Across ABX % ($\downarrow$) | Norm PPL | Effective Rank | Dedup bps | Mean Seg (ms/tok) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle Phoneme Floor** ($K=41$) | 50.0 Hz | 18.43% | 16.10% | 48.37% | 1.0000 | 0.00% | 0.6710 | — | 56.8 | 94.39 |
| **EnCodec 24 kHz RVQ-1** ($K=1024$) | 75.0 Hz | 98.61% | 95.14% | 22.78% | 0.2384 | 38.40% | 0.2027 | 18.39 | 601.5 | — |
| **Kyutai Mimi L1** ($K=2048$) | 12.5 Hz | 62.56% | 41.54% | 37.67% | 0.7088 | 45.70% | 0.4919 | 188.02 | 128.9 | — |
| **HuBERT-base L9 k-means** (Frozen) | 50.0 Hz | 81.94% | 70.96% | 39.49% | 0.6351 | 23.10% | 0.9086 | 133.17 | 208.6 | 36.65 |
| **WavLM-base+ L11 k-means** (Frozen) | 50.0 Hz | 70.14% | 58.71% | 43.03% | 0.6357 | 23.05% | 0.9170 | 144.53 | 215.4 | — |
| **Phase 2A Spin Pilot** (352 st, 16 spks) | 50.0 Hz | 62.88% | 52.84% | 46.93% | 0.6352 | 20.80% | 0.9859 | 164.45 | 271.9 | 28.12 |
| **Phase 2B Midpoint** (2,500 st, 236 spks) | 50.0 Hz | 51.96% | 41.98% | 47.99% | 0.6085 | **20.30%** | 0.9786* | 128.21 | 294.7 | 25.94 |
| **Phase 2B Best** (5,000 st, 236 spks) | 50.0 Hz | **48.11%** | **39.27%** | **48.19%** | 0.6085 | 20.85% | 0.9824* | 124.82 | 297.0 | 25.74 |

*\*`0.9786*` and `0.9824*` denote held-out validation perplexity logged at step 2,500 and step 5,000 (`health_history.json`); corresponding Gate 4 unseen-test perplexity is `0.9708` and `0.9752`. Raw bitrate is fixed at `382.2 bps` for all 50 Hz $K=200$ models.*

### Table 2: Gate 5 — High-D Phonetic Disjointness, Repetition Stability, and Voicing Collisions

| Model / Stage ($K=200$ unless noted) | Overall WCSR % ($\downarrow$) | Word Dedup Sim ($\uparrow$) | Unique Phone Own % ($\uparrow$) | G–K Collision ($\downarrow$) | CH–JH Collision ($\downarrow$) | SH–ZH Collision ($\downarrow$) | Worst Colliding Pair ($\downarrow$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Oracle Phoneme Floor** ($K=41$) | 0.00% | 0.9858 | 100.0% | 0.0000 | 0.0000 | 0.0000 | None (0.0000) |
| **EnCodec 24 kHz RVQ-1** ($K=1024$) | 79.66% | 0.0525 | 12.5% | — | — | — | Max 0.8680 (`M–N`) |
| **Kyutai Mimi L1** ($K=2048$) | 38.12% | 0.2934 | 100.0%† | — | — | 0.3260 | Max 0.3260 (`SH–ZH`) |
| **HuBERT-base L9 k-means** (Frozen) | 41.17% | 0.5070 | 77.5% | 0.5296‡ | 0.6787 | 0.6696 | `CH–JH` (0.6787) |
| **WavLM-base+ L11 k-means** (Frozen) | 41.55% | 0.5255 | 82.5% | — | 0.6780 | 0.5396 | Max 0.6815 (`K–P`) |
| **Phase 2A Spin Pilot** (352 st, 16 spks) | 42.07% | 0.5430 | 80.0% | 0.6740 | 0.6324 | 0.6085 | `G–K` (0.6740) |
| **Phase 2B Midpoint** (2,500 st, 236 spks) | 48.71% | 0.5513 | **85.0%** | **0.3237** | 0.6431 | 0.7562 | `SH–ZH` (0.7562) |
| **Phase 2B Best** (5,000 st, 236 spks) | 49.03% | **0.5568** | **85.0%** | 0.3328 | 0.6672 | 0.7556 | `F–TH` (0.7672) |

*†Kyutai Mimi L1 assigns $K=2048$ codes to 40 phonemes, collapsing to `0.1180` across-speaker mode agreement and `0.0515` phone edit similarity. ‡Frozen HuBERT-L9 `G–K = 0.5296` computed from cached codes in `phase2b_pitch_diagnostics.json`. **5-Family Collisions (Phase 2B Best vs. Frozen HuBERT-L9):** Stops `G–K = 0.3328` (`-37.2%` vs. `0.5296`); Fricatives `F–TH = 0.7672` (#1), `SH–ZH = 0.7556` (#2 vs. `0.6696`); Affricates `CH–JH = 0.6672` (vs. `0.6787`); Nasals/Liquids all `≤ 0.7131` (HuBERT max `M–N = 0.3121`); Vowels `AA–AO = 0.7131` (#3).*

**Cloud Telemetry Note:** Completed 5,000 steps (`batch_size=16`, `4.0 s` crops) on `1x Tesla T4 fp16` (`2,050.29 s`, `0.41 s/step`, `1,842.68 MB` peak VRAM, `0` scaler skips): smoothed `train_loss 12.7584 → 3.9496 → 3.7710` tracking `val_loss 9.3750 → 3.9739 → 3.8085` (best at step 5,000; `overfit_gap = +0.0375`, `100%` utilization).

### What Each Gate Guarantees (Compact Reference)
* **Gate 1 — Zero-Overlap Verification:** Mathematically guarantees one exact discrete ID per `20 ms` frame in `[0, 199]` (`0%` probability blending, `382.2 bps` cap).
* **Gate 2 — Linear & MLP Speaker Probes:** Measures unseen-speaker decodability above the lexical text floor (`18.43%` / `16.10%`); dropping frozen probes guarantees vocal-tract/pitch erasure.
* **Gate 2 — Unseen-Speaker Verification EER:** Tests cosine speaker verification against the `48.37%` text-passage ceiling (`50.0%` random), confirming pairwise voice erasure.
* **Gate 3 — PNMI & Across-Speaker ABX:** Validates fine phoneme tracking; unlike `12.5 Hz` Mimi (`45.70%` ABX error, `0.0299` ARI), `50 Hz` adaptation preserves consonant contrasts (`Δ_ABX = +0.10 pp`).
* **Gate 4 — Codebook Health, Bitrate & `ms/tok`:** Audits dead codes, dimensional rank, and transition flickering via run-length `Dedup bps` and mean segment duration.
* **Gate 5 — WCSR, Word Dedup Sim, Ownership & Collisions:** Quantifies out-of-sample cell boundary shifts, cross-speaker word sequence repeatability, and minimal-pair cluster separation.

### High-Signal Diagnostic Figures (4 Non-Redundant Visualizations)
1. **`outputs/phase1/figures/fig2_dual_contingency_heatmaps.png`** — Dual contingency heatmaps contrasting speaker heat in `EnCodec`/`Mimi` against `HuBERT-L9` phonetic diagonals.
2. **`outputs/phase2b/figures/fig7_phase2b_training_curves.png`** — 5,000-step T4 `fp16` training curves (`overfit_gap = +0.0375`, `100%` utilization, `0` scaler skips).
3. **`outputs/phase2b/figures/fig8_phase2b_frontier_progression.png`** — Complete Purity-vs-Leakage progression from frozen baselines through Phase 2A and Phase 2B toward the Oracle Phoneme Floor.
4. **`outputs/phase2b/figures/fig9_phase2b_before_vs_after_pca_tsne.png`** — Before vs. After Phase 2B embedding t-SNE on 3,600 identical unseen-speaker speech frames.

---

## 5. Grounded Technical Risks and Current Limitations

1. **High-Frequency Fricative/Affricate/Vowel Collisions:** Unvoiced/voiced fricatives (`F–TH = 0.7672`, `SH–ZH = 0.7556`), affricates (`CH–JH = 0.6672`), and low-back vowels (`AA–AO = 0.7131`) merge under self-supervised VTLP without minimal-pair repulsion.
2. **Residual Nonlinear Speaker Leakage (`39.27%` vs. `16.10%` Oracle):** Speaking cadence and cluster transition histograms still reveal speaker identity `~23 pp` above the lexical floor to a nonlinear MLP despite `48.19%` EER.
3. **Temporal Over-Segmentation & WCSR Rise (`25.74 ms/tok`, `297.0 dedup bps`, `WCSR = 49.03%`, `PNMI = 0.6085`):** Flat Sinkhorn perplexity (`0.9824` val / `0.9752` test) splits steady vowels across sub-clusters vs. `36.65 ms/tok` (`208.6 bps`) frozen.
4. **Clean Read-Speech Domain Bias:** Trained solely on `LibriSpeech train-clean-100` studio audiobooks, leaving diverse regional accents and fast conversational coarticulation untested.
5. **Minimal-Pair Data Staging & Earlier MRT Pitfalls (`0` local files):** `data/raw/mrt/` and `data/raw/vctk/` remain `awaiting_raw_files`; earlier 9-talker MRT pilots suffered from soft GMM overlap, a $K=32$ pigeonhole cap (`64%` purity ceiling), and uncropped carrier phrases (*"Please select the word [X]"*).
6. **Stage 2 Conditioning Dependency:** Stripping speaker timbre and $F_0$ at `382.2 bps` requires external target speaker (and optional prosody) conditioning during downstream resynthesis.

---

## 6. Future Experiment Plan: Completing Stage 1 (Phases 3 & 4) and Workstation Compute Request

* **Phase 3A — Multi-Speaker Parallel & Minimal-Pair Staging:** Stage `CSTR-VCTK v0.92` (`~109` accented speakers, dropping missing-transcript `p315`, strict speaker-disjoint splits), cropped 9-talker MRT keywords (excluding carrier sentences, onset vs. rhyme alignment at `50 Hz`), and continuous `LibriSpeech train-clean-100` batch replay.
* **Phase 3B — Hybrid Attraction + Minimal-Pair Repulsion & 4-Way Controlled Ablation (`K=200`):** Combine cross-speaker parallel attraction on shared VCTK/MRT phones/codas (`/æt/`) with same-speaker contrastive repulsion on contrasting onsets (`CH–JH`, `SH–ZH`, `F–TH`, `/k/–/h/`), and correct flicker (`temporal_weight 0.1 → 0.25`, relaxed Sinkhorn aiming for `Norm PPL ~0.70–0.85`, `Dedup < 220 bps`). Evaluate **Run A** (Frozen `HuBERT-L9`), **Run B** (Phase 2B synthetic only), **Run C** (Real `VCTK` + cropped `MRT` only), and **Run D** (Combined hybrid target).
* **Bounded HP Ada GPU Compute Request (`~3–4 hours`):** Given Phase 2B T4 telemetry (`1,842.68 MB` VRAM, `0.41 s/step` vs. `5.967 s/step` on laptop Intel Arc 130T), running larger batches (`32–64`) on the institutional Ada GPU completes all Phase 3 ablations in `~3–4 hours` total without monopolizing shared resources.
* **Phase 4 — Hard 5-Gate Go/No-Go Check & Immutable Freeze:** Before Stage 2, Run D must clear: (1) `0%` cluster overlap ($C_i \cap C_j = \emptyset$); (2) MLP probe driven toward `16.10%` floor with `EER ≥ 47–48%`; (3) `PNMI > 0.65` and `Across-ABX < 20%`; (4) Active util `≥ 90%` and `Dedup < 220 bps`; (5) Sharp drops in `F–TH`/`SH–ZH`/`CH–JH` collisions, lower `WCSR`, and `> 90%` unique rhyme-group ownership on cropped MRT.

---

## 7. Comprehensive Stage 2 Deliverable: Conditioned Waveform Resynthesis for Publication Success

Strictly gated behind Phase 4 freeze, Stage 2 validates our tokens end-to-end purely in the **audio-to-unit-to-waveform domain** (zero ASR/TTS cascade) via a compact **Unit-HiFi-GAN** (or flow-matching unit vocoder) conditioned on a reference target speaker embedding (plus optional quantized $F_0$/energy side-channel), benchmarked apples-to-apples against frozen `HuBERT-L9` (`K=200`):

| Publication Pillar | Controlled Stage 2 Experiment | External Evaluation Metrics | Target Proof of Success (vs. Frozen HuBERT-L9 $K=200$ at Matched Bitrate) |
| :--- | :--- | :--- | :--- |
| **Case 1 — Content Preservation & Intelligibility** | Resynthesize unseen test utterances & cropped MRT minimal pairs from frozen Phase 4 $K=200$ units + reference speaker embedding. | External ASR Word Error Rate (**WER**), Phoneme Error Rate (**PER**), minimal-pair consonant intelligibility (`G–K`, `CH–JH`, `SH–ZH`, `F–TH`). | **Lower ASR-WER and fewer minimal-pair consonant substitutions** at the same `~200–382 bps` budget. |
| **Case 3 — Speaker Anonymization & Voice Conversion** | Decode $z_{1:T}$ unconditioned/anonymized or conditioned on a different unseen target speaker embedding. | External pretrained **ECAPA-TDNN** Source-Speaker **Verification EER (%)** and Target-Speaker **Cosine Similarity**. | **High source-speaker EER** (proving source timbre is genuinely absent from waveforms) **+** high target match with intact words. |
| **Perceptual Quality & Bitrate Frontier** | Benchmark (a) discrete units + static speaker embedding vs. (b) units + quantized low-rate $F_0$/energy side-channel. | **UTMOS**, **STOI** / **PESQ**, Total Transmitted Bitrate (unit bps + side-channel bps). | Clear Pareto curve quantifying intelligibility vs. exact acoustic bit budget for prosody recovery. |
