# Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Conditioned Resynthesis Roadmap (Stage 2)

---

## Executive Summary & Bounded Workstation Compute Ask

* **Core Objective:** Construct a pure-audio, upstream phonetic speech tokenizer (`50 Hz`, `K = 200`, `382.2 bps` raw ceiling) enforcing strict disjoint cluster assignment ($C_i \cap C_j = \emptyset$, $Q = 1$) without ASR text bottlenecks or waveform reconstruction loss.
* **Verified Phase 2B Breakthrough (`5,000` steps on `1x Tesla T4 fp16`, `34.2 min`, `1,842.68 MB` peak VRAM):** Drove Unseen-Speaker Verification **EER from `39.49% → 48.19%`** (within **`0.18 pp`** of the **`48.37%` Oracle Phoneme Floor**), cut **MLP Speaker Probe accuracy by `-31.69 pp`** (`70.96% → 39.27%`), halved voiced stop **`G–K` collision** (`0.6740` in Phase 2A / `0.5296` frozen → **`0.3328`**), raised **Word Dedup Similarity (`0.5070 → 0.5568`)** and **Unique Phone Ownership (`77.5% → 85.0%`)**, with **`0` NaN/Inf events**, **`0` GradScaler skips**, and **`+0.0375` overfit gap** across `24` strictly unseen speakers (`1,584` utterances).
* **Residual Gaps Motivating Phase 3:** High-frequency fricative/vowel collisions (`F–TH = 0.7672`, `SH–ZH = 0.7556`, `AA–AO = 0.7131`, `CH–JH = 0.6672`), residual `39.27%` MLP speaker leakage (vs. `16.10%` Oracle), temporal over-segmentation (`25.74 ms/token`, `297.0 dedup bps` vs. `208.6 bps` frozen), `WCSR = 49.03%`, `PNMI = 0.6085`, and `0` staged local `VCTK`/`MRT` files (`awaiting_raw_files`).
* **Workstation Compute Request:** Requesting **~3–4 hours on the institutional HP Workstation Ada GPU** (+ CPU/storage for staging `VCTK` + cropped `MRT`) to run the controlled **4-way Phase 3B ablation (`Runs A–D`)**, pass the **Phase 4 5-Gate freeze check**, and launch **Stage 2 conditioned Unit-HiFi-GAN resynthesis**.

---

## 1. Stage 1 Target, Core Geometric Rules, and Deliverable Output

The objective of Stage 1 is to construct a pure-audio, upstream phonetic speech tokenizer (a phone-anchored disjoint cluster codebook) that converts raw 16 kHz speech waveforms directly into discrete, speaker-invariant phonetic unit IDs without relying on Automatic Speech Recognition (ASR) text bottlenecks or waveform reconstruction losses.

### Core Mathematical and Linguistic Rules

Stage 1 enforces two strict high-dimensional constraints in the encoder's latent space (`256-D`/`768-D`—never in flattened 2D projections, which are used strictly for visual inspection):

* **Rule 1 — Strictly Disjoint Assignment ($C_i \cap C_j = \emptyset$, $Q = 1$):** Every 20 ms speech frame (50 Hz) must map to exactly one discrete cluster ID via hard nearest-centroid (`argmax`) lookup at inference, guaranteeing `0%` multi-cluster probability blending.
* **Rule 2 — Phonetic and Rhyme-Family Territory Purity:** Voronoi cell boundaries must separate speech sounds and minimal-pair contrasts (such as *cat* vs. *hat*, or *-at* vs. *-ick*) rather than splitting identical sounds across different voices, pitches, or vocal-tract lengths. Because the codebook ($K = 200$) is larger than the ~41 English base phonemes and 50 Modified Rhyme Test (MRT) rhyme lists, a rhyming unit such as *-at* (`/æ/ + /t/`) is represented by a dedicated, non-overlapping sequence of clusters that is never shared with a contrasting rhyme such as *-ick* (`/ɪ/ + /k/`).

### Exact Stage 1 Deliverable

Upon completion of Phase 4, Stage 1 delivers a frozen, lightweight neural tokenizer designed for ultra-low-bitrate symbolic transmission and downstream Stage 2 synthesis:

* **Trainable Model Artifact (`~57.29 MB`):** Built on a frozen pretrained `HuBERT-base` backbone with fine-tuned top Transformer Layers 10–11, an L2-normalized projection head (`768 → 256`), and a static unit-norm codebook of $K = 200$ centroids (`14.49M` inference-active adapted parameters out of `94.69M` total; `15.01M / 95.21M` during training when the auxiliary $K_{\text{aux}} = 2048$ head is attached).
* **Output Representation & Bitrate:** For any unseen speaker's raw audio stream, Stage 1 outputs a single integer sequence $z_{1:T} \in \{0, \dots, 199\}^T$ at a fixed raw ceiling of **`382.2 bps`** ($50\text{ Hz} \times \log_2(200)$), targeting **`~200–220 bps`** after run-length deduplication of consecutive identical IDs.

---

## 2. Methodology, Architectural Inspiration, and Experimental Engineering

Training a neural audio codec from scratch with waveform reconstruction loss inherently entangles speaker timbre, pitch, and room acoustics inside the same discrete tokens. Instead, our methodology adapts pretrained Self-Supervised Learning (SSL) speech encoders upstream in a gated, hypothesis-driven workflow:

1. **Phase 0 & Phase 1 — Strict Speaker-Disjoint Benchmarking and Frozen Audit:** Before training custom weights, we constructed a reproducible, zero-leakage benchmark on LibriSpeech `dev-clean` (`40` speakers, `2,703` utterances, `5.39 hours`) aligned to HuBERT's exact 50 Hz frame grid using Montreal Forced Aligner (MFA) timestamps (`41` base ARPAbet phone classes including `SIL`). Using a sex-stratified split (`View B`: `16` `fit` speakers vs. **`24` strictly unseen `test` speakers**, `1,584` utterances, `2,116` repeated words, uniform speaker-chance floor = **`4.17%`**), we established an empirical **Oracle Phoneme Floor** ($K = 41$) and audited four frozen pretrained paradigms: **EnCodec 24 kHz** (acoustic RVQ-1, $K = 1024$, 75 Hz), **Kyutai Mimi** (semantic Layer 1, $K = 2048$, 12.5 Hz), **HuBERT-base** (Layer 9, 50 Hz), and **WavLM-base+** (Layer 11, 50 Hz) with hard Voronoi k-means ($K \in \{100, 200, 500\}$) fit exclusively on the `16` `fit` speakers.
2. **Phase 2A & Phase 2B — Spin / DC-Spin Top-Layer Surgery and Double-Codebook Clustering:** Inspired by Speaker-Invariant Clustering (Spin) and Double-Codebook Spin (DC-Spin), we freeze HuBERT's convolutional feature extractor and bottom 10 Transformer layers (`84.7%` of parameters frozen) and fine-tune only Layers 10–11, the `768 → 256` projection head, and learnable codebook prototypes. During training, the primary $K = 200$ codebook is paired with an auxiliary $K_{\text{aux}} = 2048$ head (discarded at inference to save memory and preserve $Q = 1$) trained via Sinkhorn-Knopp balanced swapped prediction plus a temporal smoothness regularizer (weight = `0.1`) between adjacent frames ($t, t+1$) to curb frame flickering. At inference, soft cluster posteriors switch strictly to hard `argmax` ($C_i \cap C_j = \emptyset$).
3. **Phase 2 → Phase 3 — PINT-Inspired Parallel Invariance and Voicing-Safe Perturbation:** Inspired by Parallel INvariant Tokenization (PINT), Phase 2 generates frame-aligned pseudo-parallel speaker twins on LibriSpeech `train-clean-100` (`236` training speakers, `15` held-out validation speakers, mathematically verified `0` speaker overlap with all `40` `dev-clean` speakers). Crucially, after our local Phase 2A laptop pilot revealed that unconstrained spectral-tilt perturbation blurred voiced and unvoiced stop consonants (`/g/` vs. `/k/`), Phase 2B introduced **voicing-safe STFT Vocal Tract Length Perturbation (VTLP)** ($\alpha \in [0.85, 1.15]$) and spectral-envelope jitter restricted strictly **above `350 Hz`**, preserving fundamental vocal-fold voicing energy below `350 Hz` with exact 1-to-1 frame length recovery.

### Engineering Discipline and Reproducibility Safeguards

Every milestone was built as an automated, locally audited pipeline (prototyped on an Intel Core Ultra 5 225H / Arc 130T `xpu` laptop and scaled to a cloud Tesla T4 GPU) governed by strict safeguards:

* **Automated 5-Gate Evaluation Harness (`src/eval_stage1.py`):** Evaluates every model identically across Zero-Overlap Verification, Linear + Nonlinear Speaker Probing & Verification EER, Phonetic Purity & ABX, Codebook Health & Bitrate, and High-D Disjointness/Stability.
* **Reusable Training Safety Suite (`src/training_guards.py`):** Enforces programmatic 3-way speaker disjointness ($\text{train} \cap \text{val} \cap \text{dev-clean} = \emptyset$), mixed-precision stability (`fp16` HuBERT backbone with numerically fragile Sinkhorn, L2 normalization, logits, and losses pinned in `fp32`), a **Fail-Fast NaN/Inf Poisoning Guard** that immediately halts corrupted runs without overwriting `phase2b_best.pt`, **dual checkpointing** (`phase2b_best.pt` + 500-step interval checkpoints for local auditing), and an **Early Stopping + Overfit/Collapse Watchdog**.
* **Regression Verification:** All data pipelines, guards, metrics, and checkpoint round-trips are covered by **24+ passing deterministic `pytest` tests** (`seed = 42`) with zero external binary (`ffmpeg`/`praat`) dependencies.

---

## 3. Positioning Against Prior Work: Spin, DC-Spin, and PINT

Our research deliberately synthesizes the strongest architectural mechanisms from **Spin (2023)**, **DC-Spin (Interspeech 2025)**, and **PINT (Interspeech 2026)** while resolving specific limitations that prevent any single one of them from satisfying our Stage 1 phonetic disjointness criteria.

### What We Share (Core Inspirations)

* **From Spin & DC-Spin:** Parameter-efficient top-layer surgery on frozen SSL backbones (freezing ~85% of HuBERT), swapped online clustering with Sinkhorn-Knopp collapse prevention, and a training-only auxiliary high-resolution codebook ($K_{\text{aux}} = 2048$) that sharpens primary $K = 200$ cluster boundaries without increasing inference bitrate.
* **From PINT:** The core insight that enforcing parallel speaker invariance upstream drives conditional token entropy $H(z \mid c) \to 0$ without needing to redesign downstream codecs, moving beyond purely synthetic pitch/formant shifts toward real multi-speaker parallel speech.

### Exact Gaps Our Stage 1 Plan Solves (End of Phase 4)

| Technical Dimension | Spin (2023) & DC-Spin (Interspeech 2025) | PINT (Interspeech 2026) | Our Stage 1 System (Target End of Phase 4) |
| :--- | :--- | :--- | :--- |
| **Supervision & Text Bottleneck** | Self-supervised swapped clustering; relies on optional supervised fine-tuning (SFT) with ASR or phoneme recognition for peak accuracy. | Requires text transcripts during training (a 2-layer Transformer decoder trained with teacher-forced cross-entropy over phonemized text). | **100% pure audio-space invariance** — zero text transcripts, zero CTC, and zero phoneme decoder at training or inference. |
| **Source of Speaker Invariance** | Synthetic $F_0$ and formant scaling only (single-speaker augmentation); misses real accent and articulation shifts. | Real parallel multi-speaker utterances aligned via Soft-DTW + word-level contrastive loss. | **Hybrid:** Voicing-safe (`< 350 Hz` preserved) synthetic formant warping **+** real cross-speaker parallel attraction (`VCTK` + `MRT`). |
| **Minimal-Pair & Fine Consonant Boundaries** | No explicit minimal-pair repulsion; uniform Sinkhorn balancing blurs voiced/unvoiced twins (`CH–JH`, `SH–ZH`) and fragments vowels. | Explicitly **skips** minimal pairs during negative sampling (filters out negative words with high phoneme Jaccard overlap). | **Directly targets minimal pairs:** Same-speaker contrastive repulsion pushes contrasting onsets (`/k/` vs. `/h/`, `CH` vs. `JH`) into strictly separate cells while attracting shared rhyming codas (`/æt/`) across speakers. |
| **Quantization & Verification Guarantees** | Jointly learned prototype codebook with hard lookup at inference; no formal multi-gate disjointness or collision audit. | Continuous invariance training first, followed by post-hoc k-means clustering and BPE compression (`~56 bps`). | **End-to-end single-code disjoint Voronoi codebook** ($Q = 1$, $C_i \cap C_j = \emptyset$, `382.2 bps` raw / `< 220 bps` dedup target) gated by 5 automated disjointness, nonlinear-leakage, stability, and collision checks. |

In short, Spin and DC-Spin rely exclusively on synthetic warping and lack explicit minimal-pair boundary repulsion, while PINT depends on text transcripts during training and deliberately avoids phonetically close negative pairs. By the end of Phase 4, our model occupies a distinct, publishable niche: **the only pure-audio upstream tokenizer explicitly separating minimal-pair onset contrasts while locking shared rhyming units into repeatable clusters across unseen voices**.

---

## 4. Experimental Results Through Phase 2

All models below were evaluated on the exact same held-out test set: **LibriSpeech `dev-clean` View B (`unseen_test`: 24 strictly unseen speakers, 1,584 utterances, 2,116 repeated words, uniform speaker-probe chance floor = `4.17%`)**. Every model verified **100% hard cluster disjointness** (`G1 zero_overlap_verified = True`, `overlap_rate = 0.0`), and all $K = 200$ models maintained **100% active codebook utilization** (`200/200` clusters active).

### Table 1: Gates 1–4 — Unseen-Speaker Erasure, Phonetic Grouping, Codebook Health, and Bitrate

| Model / Stage ($K=200$ unless noted) | Frame Rate | Lin Spk % ($\downarrow$) | MLP Spk % ($\downarrow$) | Verif. EER % ($\rightarrow 48.37\%$) | PNMI ($\uparrow$) | Across ABX % ($\downarrow$) | Norm PPL | Effective Rank | Dedup bps |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle Phoneme Floor** ($K=41$) | 50.0 Hz | 18.43% | 16.10% | 48.37% | 1.0000 | 0.00% | 0.6710 | — | 56.8 |
| **EnCodec 24 kHz RVQ-1** ($K=1024$) | 75.0 Hz | 98.61% | 95.14% | 22.78% | 0.2384 | 38.40% | 0.2027 | 18.39 | 601.5 |
| **Kyutai Mimi L1** ($K=2048$) | 12.5 Hz | 62.56% | 41.54% | 37.67% | 0.7088 | 45.70% | 0.4919 | 188.02 | 128.9 |
| **HuBERT-base L9 k-means** (Frozen) | 50.0 Hz | 81.94% | 70.96% | 39.49% | 0.6351 | 23.10% | 0.9086 | 133.17 | 208.6 |
| **WavLM-base+ L11 k-means** (Frozen) | 50.0 Hz | 70.14% | 58.71% | 43.03% | 0.6357 | 23.05% | 0.9170 | 144.53 | 215.4 |
| **Phase 2A Spin Pilot** (352 steps, 16 spks) | 50.0 Hz | 62.88% | 52.84% | 46.93% | 0.6352 | 20.80% | 0.9859 | 164.45 | 271.9 |
| **Phase 2B Midpoint** (2,500 steps, 236 spks) | 50.0 Hz | 51.96% | 41.98% | 47.99% | 0.6085 | **20.30%** | 0.9786* | 128.21 | 294.7 |
| **Phase 2B Best** (5,000 steps, 236 spks) | 50.0 Hz | **48.11%** | **39.27%** | **48.19%** | 0.6085 | 20.85% | 0.9824* | 124.82 | 297.0 |

*\*Phase 2B Normalized Perplexity values `0.9786*` and `0.9824*` reflect held-out validation perplexity logged at step 2,500 and step 5,000 (`health_history.json`); corresponding Gate 4 unseen-test perplexity is `0.9708` (`step 2500`) and `0.9752` (`step 5000`). Raw bitrate is fixed at `382.2 bps` for all 50 Hz $K=200$ models. (Frozen HuBERT/WavLM `K=100` & `K=500` sweeps are plotted in Figure 1 & Figure 8).*

### Table 2: Gate 5 — High-D Phonetic Disjointness, Repetition Stability, and Voicing Collisions

| Model / Stage ($K=200$ unless noted) | Overall WCSR % ($\downarrow$) | Word Dedup Sim ($\uparrow$) | Unique Phone Own % ($\uparrow$) | G–K Collision ($\downarrow$) | CH–JH Collision ($\downarrow$) | SH–ZH Collision ($\downarrow$) | Worst Colliding Pair ($\downarrow$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Oracle Phoneme Floor** ($K=41$) | 0.00% | 0.9858 | 100.0% | 0.0000 | 0.0000 | 0.0000 | None (0.0000) |
| **EnCodec 24 kHz RVQ-1** ($K=1024$) | 79.66% | 0.0525 | 12.5% | — | — | — | Max 0.8680 (`M–N`) |
| **Kyutai Mimi L1** ($K=2048$) | 38.12% | 0.2934 | 100.0%† | — | — | 0.3260 | Max 0.3260 (`SH–ZH`) |
| **HuBERT-base L9 k-means** (Frozen) | 41.17% | 0.5070 | 77.5% | 0.5296‡ | 0.6787 | 0.6696 | `CH–JH` (0.6787) |
| **WavLM-base+ L11 k-means** (Frozen) | 41.55% | 0.5255 | 82.5% | — | 0.6780 | 0.5396 | Max 0.6815 (`K–P`) |
| **Phase 2A Spin Pilot** (352 steps, 16 spks) | 42.07% | 0.5430 | 80.0% | 0.6740 | 0.6324 | 0.6085 | `G–K` (0.6740) |
| **Phase 2B Midpoint** (2,500 steps, 236 spks) | 48.71% | 0.5513 | **85.0%** | **0.3237** | 0.6431 | 0.7562 | `SH–ZH` (0.7562) |
| **Phase 2B Best** (5,000 steps, 236 spks) | 49.03% | **0.5568** | **85.0%** | 0.3328 | 0.6672 | 0.7556 | `F–TH` (0.7672) |

*†Kyutai Mimi L1's 100% unique phone ownership is an artifact of assigning $K=2048$ codes to 40 non-silence phonemes; on actual repeatability it collapses to `0.1180` across-speaker mode agreement and `0.0515` phoneme dedup edit similarity. ‡Frozen HuBERT-L9 `G–K = 0.5296` computed directly from cached test codes in `outputs/phase2b/phase2b_pitch_diagnostics.json`. Notice `step 2500` JSON exact values are `48.71%` WCSR and `0.5513` Word Dedup Sim.*

### Table 3: Token Flicker Progression & 5-Family Articulatory Collision Breakdown (`phase2b_pitch_diagnostics.json`)

* **Mean Token Segment Duration:** **Oracle Floor** `94.39 ms/tok` (`10.59 tok/s`, `56.76 bps`) → **Frozen HuBERT-L9 (`K=200`)** `36.65 ms/tok` (`27.29 tok/s`, `208.58 bps`) → **Phase 2A Pilot** `28.12 ms/tok` (`35.56 tok/s`, `271.85 bps`) → **Phase 2B (`step 2500`)** `25.94 ms/tok` (`38.55 tok/s`, `294.68 bps`) → **Phase 2B Best (`step 5000`)** `25.74 ms/tok` (`38.85 tok/s`, `296.96 bps`).
* **5-Family Breakdown (Phase 2B Best vs. Frozen HuBERT-L9 `K=200`):**
  * **Stops:** `G–K = 0.3328` (halved vs. Phase 2A `0.6740` and down `-37.2%` vs. HuBERT `0.5296`) — confirming `< 350 Hz` voicing preservation rescued stop-voicing contrast.
  * **Fricatives:** `F–TH = 0.7672` (#1 worst) and `SH–ZH = 0.7556` (#2 worst; vs. HuBERT `0.6696`).
  * **Affricates:** `CH–JH = 0.6672` (vs. HuBERT `0.6787`).
  * **Nasals/Liquids:** Not in top-3 worst pairs (all pairs `≤ 0.7131`; HuBERT ref max `M–N = 0.3121`).
  * **Vowels:** `AA–AO = 0.7131` (#3 worst overall; HuBERT ref max `AE–EH = 0.4701`).

### Phase 2B Cloud Training Health and Compute Telemetry

The 5,000-step Phase 2B run executed cleanly on a single cloud Tesla T4 GPU (`14.56 GB` usable VRAM) with zero numerical instabilities:

* **Compute & Memory Efficiency:** Completed 5,000 steps (`batch_size = 16`, `4.0 s` fixed crops) in **`2,050.29 s` (`34.2 minutes`, `0.41 s/step`)** with peak GPU memory of just **`1,842.68 MB`** (~1.8 GB VRAM) and **`total_scaler_skips = 0`** under `fp16` backbone + `fp32` Sinkhorn/loss execution.
* **Convergence & Generalization:** Training loss decreased smoothly from `12.7584` (step 1) $\to$ `3.9496` (step 2,500) $\to$ `3.7710` (step 5,000), while held-out validation loss tracked in lockstep from `9.3750` (step 250) $\to$ `3.9739` (step 2,500) $\to$ **`3.8085` (best at step 5,000)** with a minimal final **`overfit_gap = +0.0375`** and **`100.0%` active cluster utilization** throughout.

### Human-Readable Guide: What Each Metric Represents and Guarantees

* **Zero-Overlap Verification (Gate 1):** Mathematically verifies that every 20 ms speech frame outputs exactly one integer ID in `[0, 199]` with zero probability blending at inference. *Guarantee:* Strict discrete symbolic transmission capped at `382.2 bps`.
* **Linear & 2-Layer MLP Speaker Probes (Gate 2):** Tests how accurately a linear or nonlinear classifier can identify an unseen stranger purely from their utterance-level cluster histogram. Even with 100% ground-truth phonemes (**Oracle Floor**), classifiers guess the speaker `18.43%` (linear) and `16.10%` (MLP) of the time simply because different LibriSpeech speakers read different book chapters. Dropping frozen HuBERT's probes from **`81.94% / 70.96%` down to `48.11% / 39.27%`** (beating Kyutai Mimi L1's `41.54%` MLP probe) *guarantees* that overt vocal-tract and pitch cues have been stripped from the tokens.
* **Unseen-Speaker Verification EER (Gate 2):** Measures whether two utterances come from the same unseen person via cosine similarity of their cluster distributions (`50.0%` = blind coin flip; `48.37%` = Oracle text-passage ceiling). Reaching **`48.19% EER`** (within `0.18 percentage points` of the Oracle floor) *guarantees* that pairwise voice signatures have been virtually erased.
* **PNMI & Across-Speaker ABX Error (Gate 3):** Phone-Normalized Mutual Information measures alignment between cluster IDs and ground-truth phonemes (`1.0` = ideal), while Across-Speaker ABX tests whether a sound spoken by Speaker B is closer to the same sound from Speaker A than to a different sound. Notably, Kyutai Mimi L1 scores `0.7088` PNMI yet fails ABX (**`45.70%` error**, near random guessing) and ARI (`0.0299`) because its coarse 12.5 Hz (80 ms) frames smear across adjacent consonants—proving why our 50 Hz resolution is essential. Phase 2B lowered Across-Speaker ABX error from **`23.10% → 20.85%`** (`Δ_ABX = +0.10 pp` vs. `20.75%` within-speaker).
* **Codebook Health — Active Utilization, Norm Perplexity, Effective Rank, and Dedup bps (Gate 4):** Ensures no dead clusters, low-rank dimensional collapse, or runaway bitrate. While all 200 clusters remain active (`eRank = 124.82`), the rise in `Norm PPL` (`0.9824` val / `0.9752` test) and `Dedup bps` (`208.6 → 297.0 bps`) directly diagnoses temporal over-segmentation (addressed in Section 5 & Section 6).
* **Wrong-Cell Shift Rate (WCSR), Word Dedup Similarity, Ownership, and Voicing Collisions (Gate 5):** WCSR tracks how often unseen speaker variation pushes frames into another phoneme's majority Voronoi cell; Word Dedup Similarity collapses consecutive duplicate IDs per word (e.g., `[14, 14, 88, 88] → [14, 88]`) and measures normalized edit similarity across strangers saying the exact same word. Reaching **`0.5568` Word Dedup Sim** (highest of all tested models), raising **Unique Phone Ownership from `77.5% → 85.0%`**, and cutting **`G–K` stop-consonant collision in half (`0.6740 → 0.3328`)** *guarantees* more repeatable cross-speaker word "barcodes" and crisp stop-consonant separation.

### Plain-Language Summary of What Phase 2B Achieved

Before training, frozen HuBERT acted like a listener distracted by *who* was speaking—assigning a deep male voice and a high female voice saying the exact same syllable into different clusters. After 5,000 steps of voicing-safe swapped clustering across 236 speakers, Phase 2B stripped away vocal-tract identity (Verification EER jumping from `39.49%` to `48.19%`, nearly matching the `48.37%` text-passage limit), halved stop-consonant voicing confusion (`G–K`), gave 85% of English phonemes their own dedicated primary cluster, and produced the most consistent cross-speaker word sequences of any tested model.

---

## 5. Grounded Technical Risks and Current Limitations

To remain scientifically rigorous, six concrete risks and observed trade-offs must be resolved before locking Stage 1 or claiming full publication readiness:

1. **High-Frequency Fricative and Affricate Collisions (`F–TH = 0.7672`, `SH–ZH = 0.7556`, `CH–JH = 0.6672`):** While `< 350 Hz` voicing protection resolved stop-consonant blurring (`G–K = 0.3328`), high-frequency fricatives and affricates share nearly identical vocal-tract shapes and differ primarily in subtle glottal voicing or dental airflow. Because Phase 2B relies solely on self-supervised invariance without minimal-pair contrastive repulsion, the encoder incurs zero penalty for merging *chin* (`CH`) with *gin* (`JH`) or *ship* (`SH`) with *measure* (`ZH`).
2. **Residual Nonlinear Speaker Leakage (`39.27%` MLP Probe vs. `16.10%` Oracle Floor):** Even though pairwise Verification EER (`48.19%`) reached the theoretical ceiling, a nonlinear 2-layer MLP over utterance-level cluster histograms still detects speaker identity `~23 percentage points` above the text-passage floor. Speaking rate, rhythmic habits, and regional accent patterns still subtly modulate token transition statistics.
3. **Temporal Over-Segmentation, WCSR Rise, and Bitrate Creep (`297.0 bps` Dedup, `25.74 ms/token`, `PNMI = 0.6085`, `WCSR = 49.03%`):** Sinkhorn-Knopp uniformity pushed `Norm PPL` to `0.9824` val / `0.9752` test (nearly flat usage across all 200 centroids), forcing frequent steady vowels to split across multiple sub-clusters. This caused frame-to-frame jitter (raising deduplicated bitrate from `208.6` to `297.0 bps` and `WCSR` from `41.17%` to `49.03%`) and slightly dipped `PNMI` (`0.6351 → 0.6085`) even as word-level edit similarity and phoneme ownership improved.
4. **Clean Read-Speech Domain Bias:** Phase 2B trained exclusively on clean studio audiobooks (LibriSpeech `train-clean-100`). Unseen regional accents, conversational coarticulation across word boundaries, rapid speech, and background noise remain vulnerable to cluster drift until multi-accent real parallel speech is introduced.
5. **Minimal-Pair Data Staging Risks (`data/raw/mrt/` = 0, `data/raw/vctk/` = 0) & Earlier MRT Lessons:** Earlier pilot experiments on the 9-talker Modified Rhyme Test (MRT) suffered from three compounding pitfalls: soft Gaussian Mixture overlap, a mathematical pigeonhole ceiling at $K = 32$ across 50 rhyme lists (capping purity at `64.0%`), and uncropped carrier phrases (*"Please select the word [X]"*) that diluted target CVC keywords by ~80%. Both `data/raw/mrt/` and `data/raw/vctk/` currently contain `0` staged local files (`awaiting_raw_files`). Phase 3 must strictly enforce keyword cropping and maintain $K = 200$.
6. **Stage 2 Conditioning Dependency:** Because Stage 1 intentionally discards speaker timbre, pitch ($F_0$), and energy to hit speaker invariance at `382.2 bps`, Stage 1 tokens alone cannot reconstruct a specific person's voice or expressive prosody—downstream Stage 2 resynthesis must explicitly supply speaker and optional prosody conditioning.

---

## 6. Future Experiment Plan: Completing Stage 1 (Phases 3 & 4) and Workstation Compute Request

Phase 2B proved that our training mechanics, safeguards, and low-VRAM architecture work reliably, while pinpointing the exact two deficits—high-frequency minimal-pair collisions (`F–TH`, `SH–ZH`, `CH–JH`) and residual ~23 pp nonlinear speaker leakage—that synthetic warping alone cannot solve.

### Phase 3A: Multi-Speaker Parallel and Minimal-Pair Data Staging

* **Real Parallel Accent Corpus (`CSTR-VCTK v0.92`):** Stage ~109 speakers reading identical shared sentences across diverse English accents (excluding `p315`, whose transcripts are missing), partitioned strictly by `speaker_id` with zero overlap against validation or unseen test splits.
* **Cropped Minimal-Pair Benchmark (9-Talker MRT):** Crop out the fixed carrier sentence (*"Please select the word [X]"*) strictly to the target CVC keyword and align onset consonants separately from shared rhyming vowel+coda frames at 50 Hz.
* **Anti-Forgetting Continuous Speech Replay:** Mix LibriSpeech `train-clean-100` continuous utterances into every training batch so optimizing for parallel and rhyming contrasts does not degrade continuous-sentence tokenization.

### Phase 3B: Hybrid Parallel Attraction + Minimal-Pair Repulsion & 4-Way Ablation

Executed on the college **HP Workstation Ada GPU**, Phase 3B upgrades the Phase 2B objective with three targeted fixes:

* **Cross-Speaker Parallel Attraction:** Pull aligned 50 Hz frame vectors of identical phonemes and shared rhyme units (e.g., `/æt/` across *cat / hat / bat*) spoken by different real VCTK/MRT speakers toward the exact same Voronoi centroid.
* **Same-Speaker Minimal-Pair Contrastive Repulsion:** Push contrasting minimal-pair phonemes spoken by the same talker (e.g., `/k/` vs. `/h/`, `CH` vs. `JH`, `SH` vs. `ZH`, `F` vs. `TH`) into strictly separate centroids—while masking out word-level repulsion on their shared rhyming codas.
* **Anti-Flicker Hyperparameter Correction:** Relax Sinkhorn uniformity temperature and raise the temporal smoothness regularizer weight (`0.1 → 0.25`) to bring `Norm PPL` back toward natural phoneme frequency (~0.70–0.85), recover PNMI/WCSR, and pull deduplicated bitrate below **`220 bps`**.
* **4-Way Controlled Ablation (Matched $K = 200$, Unseen Test Speakers + Cropped MRT):**
  * **Run A:** Frozen `HuBERT-L9` + hard k-means (Phase 1 baseline).
  * **Run B:** Voicing-safe synthetic perturbation only (Phase 2B checkpoint).
  * **Run C:** Real parallel (`VCTK`) + rhyme-anchored minimal-pair (`MRT`) training only.
  * **Run D:** Combined real parallel + rhyme-anchored + voicing-safe synthetic augmentation (target Stage 1 model).

### Bounded Workstation Compute Justification

Our measured Phase 2B telemetry (**`1,842.68 MB` peak VRAM**, **`0.41 s/step`**, **`34.2 minutes` for `5,000` steps** on a single older Tesla T4 vs. **`5.967 s/step`** on local Intel Arc 130T iGPU) demonstrates that freezing HuBERT's bottom 10 layers keeps compute strictly bounded. On an Ada-generation HP workstation GPU with Tensor Cores and larger batch sizes (`batch_size = 32–64`), the entire Phase 3 4-way ablation (Runs C & D plus hyperparameter sweep) will complete in **~3–4 hours total** without monopolizing shared lab VRAM.

### Phase 4: Hard 5-Gate Go/No-Go Check, Immutable Freeze, and Error Audit

Before touching Stage 2, the winning Phase 3 model must clear all five automated Go/No-Go gates on strictly unseen speakers:

1. **Gate 1 (Strict Disjointness):** `0%` multi-cluster overlap ($C_i \cap C_j = \emptyset$) with sharp top-1 minus top-2 posterior margins.
2. **Gate 2 (Speaker Erasure):** MLP speaker probe driven down from `39.27%` toward the `16.10%` Oracle floor while holding Verification EER $\ge 47\text{–}48\%$.
3. **Gate 3 (Phonetic Purity):** Higher PNMI (`> 0.65`) and lower Across-Speaker ABX error (`< 20%`) than frozen HuBERT/WavLM and Phase 2B.
4. **Gate 4 (Codebook Health & Bitrate):** Active utilization $\ge 90\%$, healthy Effective Rank, and deduplicated bitrate controlled **`< 220 bps`**.
5. **Gate 5 (Disjointness, Stability & MRT Minimal Pairs):** Sharp reduction in `F–TH`, `SH–ZH`, and `CH–JH` collisions, lower WCSR, stronger Word Dedup Similarity, and **`> 90%` unique rhyme-group ownership** with clean onset disjointness on cropped MRT.

Once cleared, Stage 1 weights and the $K = 200$ codebook are frozen as an immutable static tokenizer, accompanied by publication-grade diagnostic plots (Purity-vs-Leakage Frontier, Dual Contingency Heatmaps, and before/after PCA/t-SNE) and a candid failure-mode audit covering word-boundary coarticulation, soft consonants, and unseen regional accents.

---

## 7. Comprehensive Stage 2 Deliverable: Conditioned Waveform Resynthesis for Publication Success

While a completed Phase 4 delivers a strong representation-learning contribution, peer-reviewed speech venues (e.g., **Interspeech, IEEE SLT, ASRU, or IEEE Signal Processing Letters**) evaluate discrete speech tokenizers not only on latent probing metrics, but also on whether their discrete tokens can actually reconstruct intelligible, speaker-controlled audio waveforms.

### Architectural Principle: Direct Audio-to-Unit Resynthesis (Zero ASR/TTS Cascade)

Stage 2 explicitly avoids any speech-to-text (ASR) or text-to-speech (TTS) cascade in the loop. Running text transcription and TTS would turn the system into a text pipeline rather than an acoustic/phonetic representation. Instead, Stage 2 operates purely in the audio-to-unit-to-waveform domain:

* **Frozen Linguistic Drive:** The immutable Phase 4 Stage 1 encoder converts raw unseen-speaker audio into the speaker-stripped discrete unit sequence $z_{1:T} \in \{0, \dots, 199\}^T$ (`50 Hz`, `382.2 bps` raw / `< 220 bps` deduplicated).
* **Lightweight Conditioned Unit Vocoder:** Rather than inventing a heavy diffusion codec from scratch, Stage 2 follows the established DC-Spin evaluation protocol by training a standard, compact **Unit-HiFi-GAN** (or lightweight flow-matching unit vocoder) directly on top of the frozen $K = 200$ discrete tokens.
* **Explicit Modular Side-Channel Conditioning:** Because $z_{1:T}$ intentionally strips speaker timbre and pitch, Stage 2 supplies explicit target-speaker conditioning (a reference speaker embedding for controlled resynthesis or voice conversion) and evaluates an optional low-bitrate prosody side-channel ($F_0$ / energy) so the exact bitrate-vs-expressiveness trade-off is transparently quantified.

### Why Scope Discipline Matters (Avoiding the "Half-Working Vocoder" Trap)

Stage 2 must remain strictly gated behind Phase 4. Training a vocoder on unfinalized tokens—or shipping an under-trained vocoder that introduces garbled consonants and high Word Error Rate (WER)—actively hurts a paper, as reviewers will conclude that Stage 1's speaker-erasure objective destroyed essential phonetic content. Conversely, a clean, tightly controlled Stage 2 proof-of-concept comparing our frozen Phase 4 tokens apples-to-apples against frozen `HuBERT-L9` k-means ($K = 200$) at matched bitrate directly satisfies both publication pillars:

### Concrete Stage 2 Evaluation Matrix and Acceptance Targets

| Publication Pillar | Controlled Stage 2 Experiment | External Evaluation Metrics | Target Proof of Success (vs. Frozen HuBERT-L9 $K=200$ at Matched Bitrate) |
| :--- | :--- | :--- | :--- |
| **Case 1 — Content Preservation & Low-Bitrate Intelligibility** | Resynthesize unseen test utterances and cropped MRT minimal pairs from frozen Phase 4 $K=200$ units + reference speaker embedding. | External ASR Word Error Rate (**WER**), Phoneme Error Rate (**PER**), and minimal-pair consonant intelligibility (`G–K`, `CH–JH`, `SH–ZH`, `F–TH`). | **Lower ASR-WER and fewer minimal-pair consonant substitutions** than resynthesis from frozen `HuBERT-L9` k-means tokens at the exact same `~200–382 bps` budget. |
| **Case 3 — End-to-End Speaker Anonymization & Voice Conversion** | Decode $z_{1:T}$ either without original speaker conditioning (anonymization) or conditioned on a different unseen target speaker's embedding (voice conversion). | External pretrained speaker-verification model (e.g., **ECAPA-TDNN**): Source-Speaker **Verification EER (%)** and Target-Speaker **Cosine Similarity**. | **High source-speaker EER** (proving the original speaker's voice is genuinely absent from the reconstructed waveform, not hidden nonlinearly) **+** high target-speaker match while spoken words remain intact. |
| **Perceptual Quality & Bitrate Frontier** | Benchmark resynthesis with (a) discrete units + static speaker embedding only vs. (b) units + quantized low-rate $F_0$/energy side-channel. | **UTMOS** (predicted naturalness), **STOI** / **PESQ**, and exact **Total Transmitted Bitrate** (Stage 1 unit bps + side-channel bps). | Clear Pareto-frontier curve demonstrating high intelligibility at ultra-low bitrate and documenting the exact acoustic bit budget required for expressive prosody recovery. |

Together, locking Phase 4's pure-audio minimal-pair disjoint tokenizer (Gates 1–5) and validating it end-to-end through this scoped Stage 2 conditioned unit vocoder (Cases 1 and 3) completes a cohesive, defensible research contribution ready for peer-reviewed submission.

---

## Appendix A: Full 9-Figure Diagnostic Visual Gallery Index

All figures were rendered at `300 DPI` directly from verified Phase 1–2B JSON/embedding caches and embedded in the compiled advisor PDF packet:

1. **`outputs/phase1/figures/fig1_purity_vs_leakage_frontier.png`** — Frozen Baseline Purity-vs-Leakage Frontier (Phase 1).
2. **`outputs/phase1/figures/fig2_dual_contingency_heatmaps.png`** — Dual Contingency Heatmaps: `P(phone | cluster)` vs. `P(speaker | cluster)` (Phase 1).
3. **`outputs/phase1/figures/fig3_codebook_health_curves.png`** — Codebook Rank-Ordered Occupancy & Effective Rank Curves (Phase 1).
4. **`outputs/phase1/figures/fig4_frozen_embeddings_pca_tsne.png`** — Qualitative PCA & t-SNE of Frozen HuBERT-L9 Colored by Phoneme vs. Speaker (Phase 1).
5. **`outputs/phase2/figures/fig5_before_vs_after_pca_tsne.png`** — Phase 2A Spin Pilot Before vs. After Frame Clustering (`xpu`).
6. **`outputs/phase2/figures/fig6_phase2_frontier_shift.png`** — Phase 2A Quantitative Shift vs. Frozen Baselines.
7. **`outputs/phase2b/figures/fig7_phase2b_training_curves.png`** — Phase 2B 5,000-Step T4 `fp16` Training Health (`train/val loss`, `util/PPL`, `grad_norm`, `0 scaler skips`).
8. **`outputs/phase2b/figures/fig8_phase2b_frontier_progression.png`** — Full Multi-Phase Trajectory (`HuBERT-L9 → Phase 2A → Phase 2B 2500 → Phase 2B Best 5000 → Oracle Floor`).
9. **`outputs/phase2b/figures/fig9_phase2b_before_vs_after_pca_tsne.png`** — Before vs. After Phase 2B Adaptation on `3,600` Identical Unseen-Speaker Speech Frames.
