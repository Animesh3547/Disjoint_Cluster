# Research Progress Report: Speaker-Invariant Disjoint Phonetic Tokenization (Stage 1) and Conditioned Resynthesis Roadmap (Stage 2)

---

## Executive Summary and Bounded Workstation Compute Request

Phase 2B fine-tuned the top two layers of `HuBERT-base` on `LibriSpeech train-clean-100` using a single Tesla T4 (`34.2 min`, `1,842.68 MB` peak GPU memory, `0` skipped half-precision updates). Unseen-speaker verification Equal Error Rate (EER) rose from `39.49%` to **`48.19%`**, sitting within `0.18` percentage points of the `48.37%` Oracle Phoneme Floor. Nonlinear speaker probe accuracy dropped by `31.69` percentage points, and voiced-stop `G–K` collision fell by half relative to Phase 2A (`0.6740 → 0.3328`).

Remaining fricative and vowel merges, residual nonlinear speaker cues, sub-segment token flickering, and unstaged local MRT and VCTK audio motivate a bounded **3–4 hour run** on the college HP Workstation Ada GPU to complete our 4-way Phase 3 ablation (`Runs A–D`), pass Phase 4 verification, and launch Stage 2 conditioned resynthesis.

---

## I. Stage 1 Goal, Cluster Rules, and Deliverable Output

The goal of Stage 1 is to build an audio-only phonetic cluster codebook that turns raw `16 kHz` speech waveforms into discrete, speaker-invariant phonetic unit IDs. The tokenizer operates without Automatic Speech Recognition (ASR) text transcripts or waveform reconstruction losses. Stage 1 enforces two geometric rules in the encoder's high-dimensional latent space (`256-D` and `768-D`, never in flattened 2D plots reserved strictly for visual inspection):

* **Rule 1 — Strictly Disjoint Assignment (`Cᵢ ∩ Cⱼ = ∅`, `Q = 1`):** Every `20 ms` frame (`50 Hz`) maps to one integer cluster ID via hard nearest-centroid (`argmax`) lookup at inference with `0%` probability blending.
* **Rule 2 — Phonetic and Rhyme-Family Territory Purity:** Voronoi boundaries separate contrasting sounds and minimal pairs (such as *cat* vs. *hat*, or *-at* vs. *-ick*) rather than splitting identical sounds across talkers of different voices or vocal-tract lengths. Because the `K = 200` codebook exceeds the ~41 English base phonemes and 50 Modified Rhyme Test (MRT) rhyme lists, a rhyming unit such as *-at* (`/æ/ + /t/`) occupies dedicated clusters never shared with *-ick* (`/ɪ/ + /k/`).
* **Exact Deliverable:** Passing Phase 4 yields a `~57.29 MB` adapted module atop frozen `HuBERT-base` (Transformer Layers `10–11`, an L2-normalized `768 → 256` projection head, and `K = 200` unit-norm centroids; `14.49M` inference-active parameters out of `94.69M` total). It turns unseen speech into a single integer stream `z₁:ₜ ∈ {0, ..., 199}ᵀ` capped at `382.2 bps` raw (`50 Hz × log₂ 200`), targeting under `220 bps` after run-length deduplication.

---

## II. Methodology and Engineering Controls

Training a neural audio codec from scratch with waveform reconstruction loss entangles voice timbre, pitch, and channel acoustics inside its tokens. Instead, Stage 1 adapts pretrained self-supervised speech encoders across progressive milestones under strict three-way speaker separation:

* **Locked Evaluation and Training Splits:** Models are scored on `LibriSpeech dev-clean` (`40` speakers, `2,703` utterances, `5.39 hours`). Montreal Forced Aligner timestamps align every clip onto a `50 Hz` frame grid (`41` base ARPAbet classes including silence). Under a sex-stratified split (`View B`, `seed = 42`), `16` fitting speakers (`1,119` utterances) are separated from **`24` unseen test speakers** (`1,584` utterances, `2,116` repeated words, `4.17%` chance floor). Phase 2B trains on `LibriSpeech train-clean-100` (`236` training speakers and `15` validation speakers), sharing zero speakers with `dev-clean`.
* **Upstream Adaptation (Phases 0–2B):** We first established an empirical Oracle Phoneme Floor (`K = 41`). We then scored four frozen baselines (`EnCodec 24 kHz RVQ-1`, `Kyutai Mimi L1`, `HuBERT-base L9`, and `WavLM-base+ L11`). Phases 2A and 2B froze HuBERT's convolutional front end and bottom 10 Transformer layers (`84.7%` frozen). Only Layers `10–11`, the projection head, and `K = 200` centroids remain trainable. Training attaches an auxiliary `K_aux = 2048` head (removed at inference to keep `Q = 1`), Sinkhorn-Knopp swapped clustering, and temporal smoothness (`0.1`). Phase 2A showed that unconstrained spectral tilt blurred voiced and unvoiced stops (`/g/` vs. `/k/`). Therefore, Phase 2B added voicing-safe STFT Vocal Tract Length Perturbation (VTLP, `α ∈ [0.85, 1.15]`) strictly above `350 Hz`. This protects fundamental voicing energy while recovering exact 1-to-1 frame lengths.
* **Safeguards and Reproducibility:** A unified five-gate evaluation suite checks every checkpoint consistently. Training keeps numerically sensitive operations (Sinkhorn scaling, L2 normalization, logits, and losses) in `fp32` while running the backbone in `fp16`. An automatic instability check halts immediately on non-finite values without overwriting the best checkpoint. Dual checkpoints, early stopping, an overfit monitor, and deterministic unit tests (`seed = 42`, zero `ffmpeg` or `praat` dependencies) keep runs reproducible.

---

## III. How Our Plan Differs From Spin, DC-Spin, and PINT

Our design combines top-layer swapped clustering from **Spin (2023)** and double-codebook training from **DC-Spin (Interspeech 2025)** with parallel invariance ideas from **PINT (Interspeech 2026)**, while avoiding text transcripts and resolving minimal-pair blind spots:

| Technical Dimension | Spin (2023) & DC-Spin (Interspeech 2025) | PINT (Interspeech 2026) | Our Stage 1 System (Target End of Phase 4) |
| :--- | :--- | :--- | :--- |
| **Supervision and Text Bottleneck** | Self-supervised swapped clustering; relies on optional supervised fine-tuning with ASR or phoneme labels for peak accuracy. | Requires text transcripts during training (2-layer Transformer decoder trained with cross-entropy over phonemized text). | **Audio-space invariance only** — zero text transcripts, zero CTC, and zero phoneme decoder at training or inference. |
| **Source of Speaker Invariance** | Synthetic fundamental frequency and formant scaling only (single-speaker augmentation); misses real accent shifts. | Real parallel multi-speaker utterances aligned via Soft-DTW and word-level contrastive loss. | **Hybrid:** Voicing-safe (`< 350 Hz` preserved) formant warping **plus** real cross-speaker parallel attraction (VCTK and MRT). |
| **Minimal-Pair Boundaries** | No explicit minimal-pair repulsion; uniform Sinkhorn balancing blurs voiced/unvoiced twins (`CH–JH`, `SH–ZH`). | Explicitly **skips** minimal pairs during negative sampling (filters out negative words with high phoneme overlap). | **Targets minimal pairs directly:** Same-speaker repulsion separates contrasting onsets (`/k/` vs. `/h/`, `CH` vs. `JH`) while attracting shared codas (`/æt/`). |
| **Quantization and Guarantees** | Learned prototype codebook with hard lookup at inference; no formal multi-gate disjointness or collision check. | Continuous invariance training first, followed by post-hoc k-means clustering and BPE compression (`~56 bps`). | **End-to-end single-code disjoint Voronoi codebook** (`Q = 1`, `Cᵢ ∩ Cⱼ = ∅`, `382.2 bps` raw / `< 220 bps` deduplicated) verified by 5 automated gates. |

At Phase 4 completion, this fills a clean niche as an audio-only tokenizer built to separate minimal-pair onsets while keeping shared rhyming codas consistent across unseen voices.

---

## IV. Experimental Results Through Phase 2

Every model was scored identically on the held-out Section II test split. All models passed Gate 1 Zero-Overlap Verification (`0%` overlap), and every `K = 200` model maintained `100%` active codebook usage (`200` of `200` clusters).

### Table I: Gates 1–4 — Unseen-Speaker Erasure, Phonetic Grouping, Codebook Health, Bitrate, and Segment Duration

| Model / Stage (`K=200` unless noted) | Rate (Hz) | Lin Spk % (`↓`) | MLP Spk % (`↓`) | EER % (`→ 48.37%`) | PNMI (`↑`) | Across ABX % (`↓`) | Norm PPL | Eff. Rank | Dedup bps | Mean Seg (`ms/tok`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle Phoneme Floor (`K=41`)** | 50.0 | 18.43% | 16.10% | 48.37% | 1.0000 | 0.00% | 0.6710 | — | 56.8 | 94.39 |
| EnCodec 24 kHz RVQ-1 (`K=1024`) | 75.0 | 98.61% | 95.14% | 22.78% | 0.2384 | 38.40% | 0.2027 | 18.39 | 601.5 | 16.63 |
| Kyutai Mimi L1 (`K=2048`) | 12.5 | 62.56% | 41.54% | 37.67% | 0.7088 | 45.70% | 0.4919 | 188.02 | 128.9 | 85.37 |
| HuBERT-base L9 k-means (Frozen) | 50.0 | 81.94% | 70.96% | 39.49% | 0.6351 | 23.10% | 0.9086 | 133.17 | 208.6 | 36.65 |
| WavLM-base+ L11 k-means (Frozen) | 50.0 | 70.14% | 58.71% | 43.03% | 0.6357 | 23.05% | 0.9170 | 144.53 | 215.4 | 35.50 |
| Phase 2A Pilot (`352` steps, `16` speakers) | 50.0 | 62.88% | 52.84% | 46.93% | 0.6352 | 20.80% | 0.9859 | 164.45 | 271.9 | 28.12 |
| Phase 2B Midpoint (`2,500` steps, `236` speakers) | 50.0 | 51.96% | 41.98% | 47.99% | 0.6085 | **20.30%** | 0.9786* | 128.21 | 294.7 | 25.94 |
| **Phase 2B Best (`5,000` steps, `236` speakers)** | 50.0 | **48.11%** | **39.27%** | **48.19%** | 0.6085 | 20.85% | 0.9824* | 124.82 | 297.0 | 25.74 |

*\*Phase 2B Normalized Perplexity values (`0.9786*` and `0.9824*`) are validation perplexity from training logs; unseen-test Gate 4 perplexity is `0.9708` (step `2,500`) and `0.9752` (step `5,000`). Raw bitrate is `382.2 bps` for all `50 Hz`, `K = 200` models.*

### Table II: Gate 5 — High-Dimensional Phonetic Disjointness, Repetition Stability, and Voicing Collisions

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

*†Kyutai Mimi L1 assigns `K = 2048` codes across `40` phonemes, which inflates dominant ownership yet drops to `0.1180` mode agreement. ‡Frozen HuBERT `G–K = 0.5296` comes from cached test cluster assignments. Five-family collisions (Phase 2B Best vs. HuBERT-L9): Stops `G–K = 0.3328` (`-37.2%` vs. `0.5296`); Fricatives `F–TH = 0.7672` (#1) and `SH–ZH = 0.7556` (#2 vs. `0.6696`); Affricates `CH–JH = 0.6672` (vs. `0.6787`); Nasals/Liquids `≤ 0.7131` (HuBERT max `M–N = 0.3121`); Vowels `AA–AO = 0.7131` (#3).*

**Cloud Training Note:** On one Tesla T4 (`~14.56 GB` VRAM, `fp16` backbone plus `fp32` clustering and losses), `5,000` steps (batch size `16`, `4.0 s` crops) ran in `2,050.29 s` (`34.2 min`, `0.41 s/step`) at `1,842.68 MB` peak memory with `0` FP16 skips. Smoothed training loss fell from `12.7584` to `3.9496` (step `2,500`) to `3.7710` (step `5,000`), matching validation loss (`9.3750 → 3.9739 → 3.8085`, overfit gap `+0.0375`).

### What Each Gate Measures and Guarantees

* **Zero-Overlap Verification (Gate 1):** Confirms mathematically that every `20 ms` frame receives one exact cluster ID in `[0, 199]` (`0%` overlap), guaranteeing symbolic coding below `382.2 bps`.
* **Linear and MLP Speaker Probes (Gate 2):** Tests whether classifiers identify unseen speakers from token histograms. Even ground-truth phonemes reach `18.43%` linear and `16.10%` MLP accuracy because LibriSpeech speakers read different **book chapters** with distinct vocabulary; lowering probes toward this floor proves timbre removal.
* **Unseen-Speaker Verification EER (Gate 2):** Evaluates pairwise voice matching via cosine similarity against the Oracle passage limit (`50.0%` represents a blind guess).
* **PNMI and Across-Speaker ABX Error (Gate 3):** Tracks phoneme clustering and cross-speaker consonant discrimination. Kyutai Mimi scores well on PNMI (`0.7088`) yet fails ABX (`45.70%` error) and ARI (`0.0299`) because `12.5 Hz` (`80 ms`) frames smear across neighboring consonants, showing why `50 Hz` framing is needed.
* **Codebook Health, Bitrate, and Segment Duration (Gate 4):** Flags dead centroids, low effective rank, and frame-to-frame transition flickering beyond natural phoneme lengths.
* **WCSR, Word Dedup Similarity, Ownership, and Collisions (Gate 5):** Tracks cross-speaker boundary shifts (`WCSR`) and collapses consecutive duplicate IDs per word (such as `[14, 14, 88, 88] → [14, 88]`) to measure whether strangers yield matching word sequences.

### Diagnostic Figures

1. [fig2_dual_contingency_heatmaps.png](file:///D:/Casper/Disjoint_cluster/outputs/phase1/figures/fig2_dual_contingency_heatmaps.png) — Conditional phone purity vs. speaker concentration across EnCodec, HuBERT-L9, and Kyutai Mimi.
2. [fig7_phase2b_training_curves.png](file:///D:/Casper/Disjoint_cluster/outputs/phase2b/figures/fig7_phase2b_training_curves.png) — Training convergence, codebook utilization, perplexity, and zero skipped updates across 5,000 steps.
3. [fig8_phase2b_frontier_progression.png](file:///D:/Casper/Disjoint_cluster/outputs/phase2b/figures/fig8_phase2b_frontier_progression.png) — Phonetic purity vs. unseen-speaker leakage trajectory across frozen baselines, Phase 2A, and Phase 2B.
4. [fig9_phase2b_before_vs_after_pca_tsne.png](file:///D:/Casper/Disjoint_cluster/outputs/phase2b/figures/fig9_phase2b_before_vs_after_pca_tsne.png) — Qualitative 2D projection on 3,600 identical frames comparing frozen HuBERT-L9 against Phase 2B Best.

---

## V. Grounded Technical Risks and Current Limitations

1. **High-Frequency Fricative, Affricate, and Vowel Collisions:** Without minimal-pair repulsion, the encoder receives no penalty for merging *chin* (`CH`) with *gin* (`JH`), *ship* (`SH`) with *measure* (`ZH`), *fin* (`F`) with *thin* (`TH`), or nearby low-back vowels (`AA–AO`).
2. **Residual Nonlinear Speaker Leakage:** Speaking cadence, rhythm, and accent still let a nonlinear MLP distinguish unseen speakers above the `16.10%` passage limit.
3. **Sinkhorn Vowel Splitting and Bitrate Creep:** Uniform Sinkhorn balancing raises perplexity near flat uniformity, splitting steady vowels across multiple clusters and increasing transition jitter relative to frozen HuBERT (`36.65 ms/token`, `208.6 bps`).
4. **Clean Read-Speech Domain Bias:** Training solely on studio audiobooks leaves regional accents, rapid coarticulation, and noisy recordings untested.
5. **Unstaged External Data and MRT Pilot Lessons:** Local MRT and VCTK directories still contain zero audio files. Earlier pilots on the 9-talker MRT corpus also showed soft GMM overlap, a `K = 32` pigeonhole cap (`64.0%` purity ceiling across 50 lists), and uncropped carrier phrases (*"Please select the word [X]"*) that diluted target words by ~80%.
6. **Stage 2 Conditioning Dependency:** Because Stage 1 strips voice timbre and fundamental frequency (`F₀`), downstream synthesis must supply explicit target speaker embeddings and optional prosody.

---

## VI. Next Steps (Phases 3 and 4) and Workstation Compute Request

* **Phase 3A — Multi-Speaker Parallel and Minimal-Pair Data Staging:** Stage CSTR-VCTK v0.92 (~109 speakers across accents, dropping speaker `p315` for missing transcripts) under strict speaker separation. Crop 9-talker MRT recordings strictly to target Consonant-Vowel-Consonant words with onset vs. rhyme alignment at `50 Hz`, mixed with continuous LibriSpeech replay batches.
* **Phase 3B — Hybrid Objective and 4-Way Controlled Ablation (`K = 200`):** Pair cross-speaker attraction on shared VCTK and MRT phonemes and codas (`/æt/`) with same-speaker repulsion on contrasting onsets (`CH–JH`, `SH–ZH`, `F–TH`, `/k/–/h/`). Relax Sinkhorn temperature and raise temporal smoothness (`0.1 → 0.25`) to bring perplexity toward `0.70–0.85` and deduplicated bitrate below `220 bps`:
  * **Run A:** Frozen HuBERT-L9 + hard k-means baseline.
  * **Run B:** Phase 2B voicing-safe synthetic perturbation only.
  * **Run C:** Real parallel (VCTK) + cropped minimal-pair (MRT) training only.
  * **Run D:** Combined real parallel + rhyme-anchored + voicing-safe synthetic target model.
* **Bounded HP Workstation Ada GPU Request (3–4 Hours):** Phase 2B needed under `2 GB` peak memory and ran at `0.41 s/step` on a Tesla T4 (vs. `5.967 s/step` on the laptop Intel Arc 130T). Using batch sizes `32–64` on the college HP Ada GPU can complete all Phase 3 ablations cleanly in 3–4 hours.
* **Phase 4 — Hard 5-Gate Freeze Check Before Stage 2:**
  1. `0%` multi-cluster overlap (`Cᵢ ∩ Cⱼ = ∅`) with strong top-1 minus top-2 margins.
  2. MLP speaker probe lowered toward `16.10%` while holding verification EER at least `47–48%`.
  3. Phonetic purity (`PNMI > 0.65`) and Across-Speaker ABX error below `20%`.
  4. Active codebook usage at least `90%`, healthy Effective Rank, and deduplicated bitrate below `220 bps`.
  5. Sharp drops in `F–TH`, `SH–ZH`, and `CH–JH` collisions, lower `WCSR`, higher Word Dedup Similarity, and over `90%` unique rhyme ownership on cropped MRT.

---

## VII. Stage 2 Deliverable: Conditioned Waveform Resynthesis

Strictly gated behind Phase 4, Stage 2 evaluates the frozen discrete units directly in the audio-to-unit-to-waveform domain with **zero ASR or TTS cascade in the loop**. Keeping Stage 2 behind Phase 4 avoids a serious risk: training a vocoder on unfinalized tokens—or shipping a half-working vocoder with garbled consonants—backfires in peer review by making reviewers suspect Stage 1 erased speech content. A compact **Unit-HiFi-GAN** conditioned on a target speaker embedding (plus an optional quantized `F₀`/energy side-channel) benchmarks Phase 4 tokens apples-to-apples against frozen `HuBERT-L9` (`K = 200`):

| Publication Pillar | Controlled Stage 2 Experiment | External Evaluation Metrics | Target Proof of Success (vs. Frozen HuBERT-L9 `K=200` at Matched Bitrate) |
| :--- | :--- | :--- | :--- |
| **Case 1 — Content Preservation and Intelligibility** | Resynthesize unseen test utterances and cropped MRT pairs from frozen Phase 4 `K = 200` units plus a reference speaker embedding. | External ASR Word Error Rate (`WER`), Phoneme Error Rate (`PER`), and minimal-pair consonant intelligibility (`G–K`, `CH–JH`, `SH–ZH`, `F–TH`). | Lower ASR-WER and fewer minimal-pair consonant substitutions at the same `~200–382 bps` budget. |
| **Case 3 — Anonymization and Voice Conversion** | Decode `z₁:ₜ` either anonymized or conditioned on a different unseen target speaker's embedding. | External pretrained **ECAPA-TDNN** Source-Speaker Verification EER (`%`) and Target-Speaker Cosine Similarity. | High source-speaker EER (proving original timbre is absent from reconstructed audio) plus strong target match. |
| **Perceptual Quality and Total Bitrate** | Compare (a) discrete units plus static speaker embedding vs. (b) units plus quantized low-rate `F₀`/energy side-channel. | `UTMOS`, `STOI` / `PESQ`, and Total Transmitted Bitrate (Stage 1 unit bps + side-channel bps). | Clear trade-off curve quantifying intelligibility vs. exact acoustic bit budget for prosody recovery. |
