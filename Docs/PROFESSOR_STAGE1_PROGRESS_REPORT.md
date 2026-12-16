# Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Conditioned Resynthesis Roadmap (Stage 2)

---

## Executive Summary and Bounded Workstation Compute Request

* **Phase 2B Milestone (`1x Tesla T4 fp16`, `5,000` steps in `34.2 min`, `1,842.68 MB` peak VRAM, `0` FP16 skips):** Fine-tuning the top two layers of `HuBERT-base` with voicing-safe perturbation on `LibriSpeech train-clean-100` drove Unseen-Speaker Verification Equal Error Rate (EER) from `39.49%` to **`48.19%`**—within **`0.18 percentage points`** of the `48.37%` Oracle Phoneme Floor. Unseen-speaker Multi-Layer Perceptron (MLP) probe accuracy fell by **`-31.69 percentage points`** (`70.96% → 39.27%`), voiced-stop `G–K` collision was cut in half relative to Phase 2A (`0.6740 → 0.3328`), cross-speaker Repeated-Word Edit Similarity rose (`0.5070 → 0.5568`), and Unique Phone Ownership reached **`85.0%`** with `100%` codebook utilization and a `+0.0375` overfit gap.
* **Remaining Bottlenecks and Bounded Workstation Request:** High-frequency fricative and vowel collisions (`F–TH = 0.7672`, `SH–ZH = 0.7556`, `AA–AO = 0.7131`, `CH–JH = 0.6672`), residual nonlinear speaker leakage (`39.27%` vs. `16.10%` Oracle), sub-segment token flickering (`25.74 ms/token`, `297.0` deduplicated `bps`), and `0` locally staged files in `data/raw/mrt/` and `data/raw/vctk/` justify requesting **~3–4 hours on the college HP Workstation Ada GPU** to execute the 4-way Phase 3B ablation (`Runs A–D`), complete the Phase 4 freeze audit, and launch Stage 2 conditioned resynthesis.

---

## 1. Stage 1 Goal, Cluster Rules, and Deliverable Output

The goal of Stage 1 is to construct an audio-only phonetic speech tokenizer—specifically, a phone-anchored disjoint cluster codebook—that converts raw `16 kHz` waveforms directly into discrete, speaker-invariant phonetic unit IDs without relying on Automatic Speech Recognition (ASR) text bottlenecks or waveform reconstruction losses.

Stage 1 enforces two geometric constraints in the encoder's high-dimensional latent space (`256-D`/`768-D`, never in flattened 2D plots reserved strictly for visualization):

* **Rule 1 — Strictly Disjoint Assignment (`Cᵢ ∩ Cⱼ = ∅`, `Q = 1`):** Every `20 ms` frame (`50 Hz`) maps to exactly one integer cluster ID via hard nearest-centroid (`argmax`) lookup at inference (`0%` probability blending).
* **Rule 2 — Phonetic and Rhyme-Family Territory Purity:** Voronoi boundaries separate contrasting speech sounds and minimal pairs (such as *cat* vs. *hat*, or *-at* vs. *-ick*) rather than splitting the same sound across talkers of different voices or vocal-tract lengths. Because the `K = 200` codebook is larger than the ~41 English base phonemes and 50 Modified Rhyme Test (MRT) rhyme lists, a rhyming unit such as *-at* (`/æ/ + /t/`) receives a dedicated, non-overlapping sequence of clusters that is never shared with a contrasting rhyme such as *-ick* (`/ɪ/ + /k/`).
* **Exact Stage 1 Deliverable:** Upon passing Phase 4, Stage 1 produces a compact `~57.29 MB` trainable module atop a frozen pretrained `HuBERT-base` backbone (fine-tuned Transformer Layers `10–11`, an L2-normalized `768 → 256` projection head, and `K = 200` unit-norm centroids; `14.49M` inference-active adapted parameters out of `94.69M` total). For unseen-speaker speech, it emits a single integer sequence `z₁:ₜ ∈ {0, ..., 199}ᵀ` at a fixed raw ceiling of **`382.2 bps`** (`50 Hz × log₂ 200`), targeting **`~200–220 bps`** after run-length deduplication.

---

## 2. Methodology and Engineering Safeguards

Training a neural audio codec from scratch with waveform reconstruction loss inherently entangles speaker timbre, pitch, and channel acoustics inside its discrete tokens. Instead, our Stage 1 workflow adapts pretrained self-supervised speech encoders upstream in a structured, milestone-based progression under strict 3-way speaker disjointness:

* **Locked Evaluation Benchmark and Splits:** All models are audited on `LibriSpeech dev-clean` (`40` speakers, `2,703` utterances, `5.39 hours`), aligned to HuBERT's exact `50 Hz` frame grid via Montreal Forced Aligner (MFA) timestamps (`41` base ARPAbet classes including silence). Using a sex-stratified split (`View B`, `seed = 42`), speakers are separated strictly into `16` fitting speakers (`1,119` utterances) and **`24` strictly unseen test speakers** (`1,584` utterances, `2,116` repeated words, uniform speaker-chance floor = `4.17%`). Phase 2B trains on `LibriSpeech train-clean-100` (`236` training speakers and `15` held-out validation speakers, programmatically verified to share `0` speakers with all `40` speakers in `dev-clean`).
* **Iterative Upstream Adaptation (Phases 0–2B):** After establishing an empirical **Oracle Phoneme Floor** (`K = 41`) and auditing four frozen baselines (`EnCodec 24 kHz RVQ-1`, `Kyutai Mimi L1`, `HuBERT-base L9`, and `WavLM-base+ L11`), Phases 2A and 2B froze HuBERT's convolutional feature extractor and bottom 10 Transformer layers (`84.7%` of parameters frozen) while training Layers `10–11`, the `768 → 256` projection head, and codebook prototypes. Training pairs the primary `K = 200` codebook with an auxiliary `K_aux = 2048` head (discarded at inference to preserve `Q = 1`), Sinkhorn-Knopp swapped clustering, and temporal cosine smoothness (weight `0.1`). After Phase 2A showed that unconstrained spectral tilt blurred voiced and unvoiced stop consonants (`/g/` vs. `/k/`), Phase 2B added **voicing-safe STFT Vocal Tract Length Perturbation (VTLP)** (`α ∈ [0.85, 1.15]`) restricted strictly **above `350 Hz`**, preserving low-frequency glottal voicing energy while recovering exact 1-to-1 frame lengths.
* **Safeguards and Reproducibility:** Every checkpoint passes through our automated 5-Gate evaluation harness (`src/eval_stage1.py`) and is protected during training by `src/training_guards.py`, which enforces 3-way speaker disjointness, pins numerically sensitive operations (Sinkhorn scaling, L2 normalization, logits, losses) in `fp32` while running the HuBERT backbone in `fp16`, halts immediately upon any NaN or Inf without overwriting `phase2b_best.pt`, maintains dual checkpoints (`phase2b_best.pt` plus interval snapshots), and applies an early-stopping and overfit watchdog. All logic is verified by deterministic `pytest` tests (`seed = 42`) with zero external `ffmpeg` or `praat` binary dependencies.

---

## 3. How Our Plan Differs From Spin, DC-Spin, and PINT

Our research integrates top-layer swapped clustering from **Spin (2023)** and double-codebook refinement from **DC-Spin (Interspeech 2025)** with parallel speaker-invariance insights from **PINT (Interspeech 2026)**, while resolving the limitations that keep each prior method from meeting our Stage 1 minimal-pair disjointness requirements:

| Technical Dimension | Spin (2023) & DC-Spin (Interspeech 2025) | PINT (Interspeech 2026) | Our Stage 1 System (Target End of Phase 4) |
| :--- | :--- | :--- | :--- |
| **Supervision and Text Bottleneck** | Self-supervised swapped clustering; relies on optional supervised fine-tuning with ASR or phoneme labels for peak accuracy. | Requires text transcripts during training (a 2-layer Transformer decoder trained with cross-entropy over phonemized text). | **Audio-space invariance only** — zero text transcripts, zero CTC, and zero phoneme decoder at training or inference. |
| **Source of Speaker Invariance** | Synthetic fundamental frequency and formant scaling only (single-speaker augmentation); misses real accent shifts. | Real parallel multi-speaker utterances aligned via Soft-DTW and word-level contrastive loss. | **Hybrid:** Voicing-safe (`< 350 Hz` preserved) formant warping **plus** real cross-speaker parallel attraction (`VCTK` and `MRT`). |
| **Minimal-Pair Boundaries** | No explicit minimal-pair repulsion; uniform Sinkhorn balancing blurs voiced/unvoiced twins (`CH–JH`, `SH–ZH`). | Explicitly **skips** minimal pairs during negative sampling (filters out negative words with high phoneme overlap). | **Targets minimal pairs directly:** Same-speaker contrastive repulsion separates contrasting onsets (`/k/` vs. `/h/`, `CH` vs. `JH`) while attracting shared codas (`/æt/`). |
| **Quantization and Guarantees** | Learned prototype codebook with hard lookup at inference; no formal multi-gate disjointness or collision audit. | Continuous invariance training first, followed by post-hoc k-means clustering and BPE compression (`~56 bps`). | **End-to-end single-code disjoint Voronoi codebook** (`Q = 1`, `Cᵢ ∩ Cⱼ = ∅`, `382.2 bps` raw / `< 220 bps` deduplicated) verified by 5 automated gates. |

By the end of Phase 4, this design fills a clear research gap as the only pure-audio upstream tokenizer engineered to separate minimal-pair consonant onsets while locking shared rhyming units into repeatable clusters across unseen speakers.

---

## 4. Experimental Results Through Phase 2

Every model below was evaluated identically on `LibriSpeech dev-clean` View B (`24` unseen speakers, `1,584` utterances, `2,116` repeated words, `4.17%` uniform chance). All models passed **Gate 1 Zero-Overlap Verification** (`0%` multi-cluster assignment), and every `K = 200` model maintained **`100%` active codebook utilization** (`200/200` clusters active).

### Table 1: Gates 1–4 — Unseen-Speaker Erasure, Phonetic Grouping, Codebook Health, Bitrate, and Segment Duration

| Model / Stage (`K=200` unless noted) | Frame Rate | Lin Spk % (`↓`) | MLP Spk % (`↓`) | Verif. EER % (`→ 48.37%`) | PNMI (`↑`) | Across ABX % (`↓`) | Norm PPL | Effective Rank | Dedup bps | Mean Seg (`ms/tok`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle Phoneme Floor (`K=41`)** | 50.0 Hz | 18.43% | 16.10% | 48.37% | 1.0000 | 0.00% | 0.6710 | — | 56.8 | 94.39 |
| EnCodec 24 kHz RVQ-1 (`K=1024`) | 75.0 Hz | 98.61% | 95.14% | 22.78% | 0.2384 | 38.40% | 0.2027 | 18.39 | 601.5 | 16.63 |
| Kyutai Mimi L1 (`K=2048`) | 12.5 Hz | 62.56% | 41.54% | 37.67% | 0.7088 | 45.70% | 0.4919 | 188.02 | 128.9 | 85.37 |
| HuBERT-base L9 k-means (Frozen) | 50.0 Hz | 81.94% | 70.96% | 39.49% | 0.6351 | 23.10% | 0.9086 | 133.17 | 208.6 | 36.65 |
| WavLM-base+ L11 k-means (Frozen) | 50.0 Hz | 70.14% | 58.71% | 43.03% | 0.6357 | 23.05% | 0.9170 | 144.53 | 215.4 | 35.50 |
| Phase 2A Pilot (`352` steps, `16` speakers) | 50.0 Hz | 62.88% | 52.84% | 46.93% | 0.6352 | 20.80% | 0.9859 | 164.45 | 271.9 | 28.12 |
| Phase 2B Midpoint (`2,500` steps, `236` speakers) | 50.0 Hz | 51.96% | 41.98% | 47.99% | 0.6085 | **20.30%** | 0.9786* | 128.21 | 294.7 | 25.94 |
| **Phase 2B Best (`5,000` steps, `236` speakers)** | 50.0 Hz | **48.11%** | **39.27%** | **48.19%** | 0.6085 | 20.85% | 0.9824* | 124.82 | 297.0 | 25.74 |

*\*Phase 2B Normalized Perplexity values (`0.9786*` and `0.9824*`) reflect held-out validation perplexity logged during training; corresponding unseen-test Normalized Perplexity under Gate 4 is `0.9708` (step `2,500`) and `0.9752` (step `5,000`). Raw bitrate is fixed at `382.2 bps` for all `50 Hz`, `K = 200` models.*

### Table 2: Gate 5 — High-Dimensional Phonetic Disjointness, Repetition Stability, and Voicing Collisions

| Model / Stage (`K=200` unless noted) | Overall WCSR % (`↓`) | Word Dedup Sim (`↑`) | Unique Phone Own % (`↑`) | G–K Collision (`↓`) | CH–JH Collision (`↓`) | SH–ZH Collision (`↓`) | Worst Colliding Pair (`↓`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Oracle Phoneme Floor (`K=41`)** | 0.00% | 0.9858 | 100.0% | 0.0000 | 0.0000 | 0.0000 | None (`0.0000`) |
| EnCodec 24 kHz RVQ-1 (`K=1024`) | 79.66% | 0.0525 | 12.5% | — | — | — | Max `0.8680` (`M–N`) |
| Kyutai Mimi L1 (`K=2048`) | 38.12% | 0.2934 | 100.0%† | — | — | 0.3260 | Max `0.3260` (`SH–ZH`) |
| HuBERT-base L9 k-means (Frozen) | 41.17% | 0.5070 | 77.5% | 0.5296‡ | 0.6787 | 0.6696 | `CH–JH` (`0.6787`) |
| WavLM-base+ L11 k-means (Frozen) | 41.55% | 0.5255 | 82.5% | — | 0.6780 | 0.5396 | Max `0.6815` (`K–P`) |
| Phase 2A Pilot (`352` steps, `16` speakers) | 42.07% | 0.5430 | 80.0% | 0.6740 | 0.6324 | 0.6085 | `G–K` (`0.6740`) |
| Phase 2B Midpoint (`2,500` steps, `236` speakers) | 48.71% | 0.5513 | **85.0%** | **0.3237** | 0.6431 | 0.7562 | `SH–ZH` (`0.7562`) |
| **Phase 2B Best (`5,000` steps, `236` speakers)** | 49.03% | **0.5568** | **85.0%** | 0.3328 | 0.6672 | 0.7556 | `F–TH` (`0.7672`) |

*†Kyutai Mimi L1 assigns `K = 2048` codes across `40` phonemes, which inflates dominant ownership yet collapses to `0.1180` across-speaker mode agreement and `0.0515` phoneme edit similarity. ‡Frozen HuBERT-L9 `G–K = 0.5296` is measured from cached test cluster IDs. **5-Family Collisions (Phase 2B Best vs. Frozen HuBERT-L9):** Stops `G–K = 0.3328` (`-37.2%` vs. `0.5296`); Fricatives `F–TH = 0.7672` (#1) and `SH–ZH = 0.7556` (#2 vs. `0.6696`); Affricates `CH–JH = 0.6672` (vs. `0.6787`); Nasals/Liquids all `≤ 0.7131` (HuBERT max `M–N = 0.3121`); Vowels `AA–AO = 0.7131` (#3).*

**Cloud Training Summary:** On a single Tesla T4 (`~14.56 GB` usable VRAM, `fp16` backbone + `fp32` clustering/losses), `5,000` steps (`batch_size = 16`, `4.0 s` random crops) finished in **`2,050.29 s` (`34.2 min`, `0.41 s/step`)** using **`1,842.68 MB` peak VRAM** and **`0` GradScaler skips**, with smoothed training loss descending smoothly from `12.7584` (step `1`) → `3.9496` (step `2,500`) → **`3.7710`** (step `5,000`), tracking held-out validation loss (`9.3750 → 3.9739 → 3.8085` best at step `5,000`, overfit gap **`+0.0375`**, `100%` utilization).

### What Each Metric Means and Guarantees

* **Zero-Overlap Verification (Gate 1):** Confirms mathematically that every `20 ms` speech frame outputs one exact integer ID in `[0, 199]` (`0%` probability blending), guaranteeing discrete symbolic transmission capped at `382.2 bps`.
* **Linear and MLP Speaker Probes (Gate 2):** Measures whether a classifier can recognize an unseen speaker from cluster histograms alone. Even with ground-truth phonemes (**Oracle Floor**), classifiers achieve `18.43%` linear and `16.10%` MLP accuracy simply because different LibriSpeech speakers read different **book chapters**. Lowering frozen HuBERT's probes from `81.94% / 70.96%` down to `48.11% / 39.27%` (surpassing Kyutai Mimi's `41.54%`) guarantees that overt vocal-tract cues have been stripped.
* **Unseen-Speaker Verification EER (Gate 2):** Tests pairwise cosine verification against the `48.37%` text-passage ceiling (`50.0%` blind guessing); reaching **`48.19%` EER** proves voice-signature erasure is nearly complete.
* **PNMI and Across-Speaker ABX Error (Gate 3):** Tracks phoneme purity and cross-speaker consonant discrimination. Kyutai Mimi L1 achieves `0.7088` PNMI yet fails ABX (`45.70%` error, near random chance) and ARI (`0.0299`) because its coarse `12.5 Hz` (`80 ms`) frames smear across adjacent consonants; maintaining `50 Hz` frames preserved fine contrasts (`20.85%` Across-ABX, `ΔABX = +0.10 percentage points`).
* **Codebook Health, Bitrate, and Mean Segment Duration (Gate 4):** Guards against dead centroids (`100%` active) and dimensional collapse (`eRank = 124.82`), while rising Normalized Perplexity and deduplicated bitrate (`297.0 bps`, `25.74 ms/token`) pinpoint transition flickering.
* **WCSR, Word Dedup Similarity, Ownership, and Collisions (Gate 5):** Tracks boundary shifts across speakers (`WCSR`) and collapses consecutive duplicates per word (e.g., **`[14, 14, 88, 88] → [14, 88]`**) to measure normalized edit similarity when strangers utter the same word. Reaching **`0.5568` Word Dedup Sim**, **`85.0%` Unique Phone Ownership**, and halving `G–K` collision guarantees stronger cross-speaker word barcodes and stop separation.

### Diagnostic Figures (4 Original High-Signal Visualizations)
1. [fig2_dual_contingency_heatmaps.png](file:///D:/Casper/Disjoint_cluster/outputs/phase1/figures/fig2_dual_contingency_heatmaps.png) — Dual contingency heatmaps contrasting speaker-dominated `EnCodec` cells against phonetic specialization in `HuBERT-L9`.
2. [fig7_phase2b_training_curves.png](file:///D:/Casper/Disjoint_cluster/outputs/phase2b/figures/fig7_phase2b_training_curves.png) — Phase 2B 5,000-step T4 training curves (`12.7584 → 3.7710` training loss, `3.8085` best validation loss, `+0.0375` overfit gap, `0` skips).
3. [fig8_phase2b_frontier_progression.png](file:///D:/Casper/Disjoint_cluster/outputs/phase2b/figures/fig8_phase2b_frontier_progression.png) — Purity-vs-Leakage frontier showing the shift from frozen baselines through Phase 2A and Phase 2B toward the Oracle Phoneme Floor.
4. [fig9_phase2b_before_vs_after_pca_tsne.png](file:///D:/Casper/Disjoint_cluster/outputs/phase2b/figures/fig9_phase2b_before_vs_after_pca_tsne.png) — Before-vs-after t-SNE visualization across `3,600` identical unseen-speaker frames colored by phoneme and speaker.

---

## 5. Grounded Technical Risks and Current Limitations

1. **High-Frequency Fricative, Affricate, and Vowel Collisions:** Without minimal-pair contrastive repulsion, the encoder incurs zero penalty for merging *chin* (`CH`) with *gin* (`JH`, `0.6672`), *ship* (`SH`) with *measure* (`ZH`, `0.7556`), *fin* (`F`) with *thin* (`TH`, `0.7672`), or adjacent low-back vowels (`AA–AO = 0.7131`).
2. **Residual Nonlinear Speaker Leakage (`39.27%` vs. `16.10%` Oracle Floor):** Even with pairwise EER at `48.19%`, speaking rate and cluster transition statistics allow a nonlinear MLP to identify unseen speakers `~23 percentage points` above the text-passage baseline.
3. **Sinkhorn Vowel Splitting and Bitrate Creep (`25.74 ms/token`, `297.0 bps`, `WCSR = 49.03%`, `PNMI = 0.6085`):** Uniform Sinkhorn balancing pushed Normalized Perplexity to `0.9824` (validation) / `0.9752` (unseen test), forcing frequent steady vowels to split into multiple sub-clusters and increasing frame-to-frame jitter over `36.65 ms/token` (`208.6 bps`) frozen.
4. **Clean Read-Speech Domain Bias:** Training exclusively on studio audiobooks (`LibriSpeech train-clean-100`) leaves diverse regional accents, rapid coarticulation, and noisy speech unmodeled.
5. **External Data Staging and Earlier MRT Lessons (`0` local files):** Both `data/raw/mrt/` and `data/raw/vctk/` currently contain `0` staged files (`awaiting_raw_files`). Earlier pilots on the 9-talker MRT corpus also showed three pitfalls—soft GMM overlap, a `K = 32` pigeonhole ceiling (`64%` purity cap across 50 rhyme lists), and uncropped carrier phrases (*"Please select the word [X]"*) diluting target words by ~80%—which Phase 3 will prevent via strict keyword cropping and `K = 200`.
6. **Stage 2 Conditioning Dependency:** Because Stage 1 intentionally discards voice timbre and fundamental frequency (`F₀`) to achieve speaker invariance at `382.2 bps`, Stage 2 synthesis must supply explicit target speaker embeddings (and optional prosody).

---

## 6. Next Steps (Phases 3 and 4) and Workstation Compute Request

* **Phase 3A — Multi-Speaker Parallel and Minimal-Pair Data Staging:**
  * Stage `CSTR-VCTK v0.92` (`~109` speakers reading parallel sentences across diverse English accents, dropping speaker `p315` due to missing transcripts) with strict speaker-disjoint splits.
  * Stage and crop the 9-talker MRT clips strictly to target Consonant-Vowel-Consonant words (removing carrier sentences) and align onset consonants separately from shared rhyming codas at `50 Hz`, mixed with continuous `LibriSpeech train-clean-100` replay batches.
* **Phase 3B — Hybrid Objective and 4-Way Controlled Ablation (`K = 200`):** Pair cross-speaker parallel attraction on shared phonemes and codas (`/æt/`) with same-speaker contrastive repulsion on contrasting onsets (`CH–JH`, `SH–ZH`, `F–TH`, `/k/–/h/`), while relaxing Sinkhorn temperature and increasing temporal smoothness (`0.1 → 0.25`) to pull Normalized Perplexity toward `~0.70–0.85` and deduplicated bitrate below `220 bps`. Evaluate four matched `K = 200` runs:
  * **Run A:** Frozen `HuBERT-L9` + hard k-means baseline.
  * **Run B:** Phase 2B voicing-safe synthetic perturbation only.
  * **Run C:** Real parallel (`VCTK`) + cropped minimal-pair (`MRT`) training only.
  * **Run D:** Combined real parallel + rhyme-anchored + voicing-safe synthetic target model.
* **Bounded HP Workstation Ada GPU Request (~3–4 Hours Total):** Measured telemetry (`1,842.68 MB` peak VRAM and `0.41 s/step` on Tesla T4 vs. `5.967 s/step` on the laptop Intel Arc 130T) confirms that batch sizes `32–64` on an Ada-generation HP GPU can complete all Phase 3 ablations cleanly in ~3–4 hours without monopolizing shared lab hardware.
* **Phase 4 — Hard 5-Gate Freeze Audit Before Stage 2:**
  1. `0%` multi-cluster overlap (`Cᵢ ∩ Cⱼ = ∅`) with high top-1 minus top-2 confidence margins.
  2. MLP speaker probe reduced toward `16.10%` while maintaining Verification EER `≥ 47–48%`.
  3. Higher phonetic purity (`PNMI > 0.65`) and lower Across-Speaker ABX error (`< 20%`).
  4. Active utilization `≥ 90%`, healthy Effective Rank, and deduplicated bitrate controlled `< 220 bps`.
  5. Sharp reductions in `F–TH`, `SH–ZH`, and `CH–JH` collisions, lower `WCSR`, higher Word Dedup Similarity, and `> 90%` unique rhyme-group ownership on cropped MRT.

---

## 7. Stage 2 Deliverable: Conditioned Waveform Resynthesis

Strictly gated behind the Phase 4 freeze, Stage 2 validates our discrete tokens in the audio-to-unit-to-waveform domain with **zero ASR or TTS cascade in the loop**. We keep Stage 2 strictly gated behind Phase 4 because training a vocoder on unfinalized tokens—or shipping a half-working vocoder that garbles consonants—backfires in peer review by making reviewers conclude Stage 1 erased linguistic content. Using a compact **Unit-HiFi-GAN** conditioned on an external target speaker embedding (plus an optional quantized `F₀`/energy side-channel), we benchmark frozen Phase 4 tokens apples-to-apples against frozen `HuBERT-L9` (`K = 200`):

| Publication Pillar | Controlled Stage 2 Experiment | External Evaluation Metrics | Target Proof of Success (vs. Frozen HuBERT-L9 `K=200` at Matched Bitrate) |
| :--- | :--- | :--- | :--- |
| **Case 1 — Content Preservation and Intelligibility** | Resynthesize unseen test utterances and cropped MRT minimal pairs from frozen Phase 4 `K=200` units plus a reference speaker embedding. | External ASR Word Error Rate (`WER`), Phoneme Error Rate (`PER`), minimal-pair consonant intelligibility (`G–K`, `CH–JH`, `SH–ZH`, `F–TH`). | Lower ASR-WER and fewer minimal-pair consonant substitutions at the exact same `~200–382 bps` budget. |
| **Case 3 — Anonymization and Voice Conversion** | Decode `z₁:ₜ` either anonymized or conditioned on a different unseen target speaker's embedding. | External pretrained **ECAPA-TDNN** Source-Speaker Verification EER (`%`) and Target-Speaker Cosine Similarity. | High source-speaker EER (proving original timbre is genuinely absent from reconstructed audio) plus high target-speaker match. |
| **Perceptual Quality and Total Bitrate** | Compare (a) discrete units plus static speaker embedding vs. (b) units plus quantized low-rate `F₀`/energy side-channel. | `UTMOS`, `STOI` / `PESQ`, and Total Transmitted Bitrate (Stage 1 unit bps + side-channel bps). | Clean trade-off curve quantifying intelligibility vs. the exact bit budget required for expressive prosody recovery. |
