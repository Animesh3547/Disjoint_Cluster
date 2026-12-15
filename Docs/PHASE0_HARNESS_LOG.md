# Phase 0 (Part A) — Stage 1 Evaluation Harness Log

- **Date:** 2026-12-15
- **Workspace:** `D:\Casper\Disjoint_cluster`
- **Interpreter:** `.venv\Scripts\python.exe` (Python 3.10.8, created with `--system-site-packages`)
- **Random Seed:** `42`

## 1. Environment Verification
Command:
```powershell
.venv\Scripts\python.exe -c "import numpy, scipy, sklearn, pytest, soundfile, textgrids; print('ENV_OK')"
```
Output: `ENV_OK`

## 2. Unit Test Results (`pytest -v`)
Command:
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Result: **6 passed, 1 warning in 13.84s**

- `tests/test_eval_stage1.py::test_1_oracle_phoneme_ids` — **PASSED**
- `tests/test_eval_stage1.py::test_2_collapsed_constant_codebook` — **PASSED**
- `tests/test_eval_stage1.py::test_3_pure_speaker_id_tokens` — **PASSED**
- `tests/test_eval_stage1.py::test_4_uniform_random_tokens_across_unseen_speakers` — **PASSED**
- `tests/test_eval_stage1.py::test_5_low_rank_codebook_matrix` — **PASSED**
- `tests/test_eval_stage1.py::test_gate1_rejects_overlap_and_computes_posteriors` — **PASSED**

## 3. Verified Metric Schema (`evaluate_stage1`)

- **`metadata`**: `seed`, `num_clusters`, `frame_rate_hz`, `n_utterances`
- **`gate1_zero_overlap`**: `zero_overlap_verified`, `overlap_rate`, `multi_cluster_frames`, `invalid_or_null_frames`, `total_frames`, `mean_posterior_entropy_bits`, `mean_top1_top2_margin`
- **`gate2_speaker_erasure`**: `n_test_speakers`, `n_test_utterances`, `n_probe_cv_splits`, `uniform_chance_floor`, `linear_probe_accuracy`, `linear_probe_macro_f1`, `mlp_probe_accuracy`, `mlp_probe_macro_f1`, `nonlinear_minus_linear_gap`, `linear_random_control_accuracy`, `mlp_random_control_accuracy`, `linear_selectivity`, `mlp_selectivity`, `verification_eer`, `verification_eer_pct`, `conditional_speaker_entropy_bits`, `normalized_conditional_speaker_entropy`, `speaker_cluster_mutual_info_bits`, `min_active_cluster_frame_count`, `median_active_cluster_frame_count`, `low_count_clusters_lt_30`
- **`gate3_phonetic_grouping`**: `pnmi`, `phone_purity`, `cluster_purity`, `ami`, `ari`, `within_speaker_abx_error`, `across_speaker_abx_error`, `abx_speaker_drift_gap`, `abx_within_triplets`, `abx_across_triplets`
- **`gate4_codebook_health`**: `num_clusters`, `active_clusters`, `active_utilization`, `active_utilization_pct`, `perplexity`, `normalized_perplexity`, `effective_rank`, `effective_rank_ratio`, `frame_rate_hz`, `raw_bitrate_bps`, `deduplicated_bitrate_bps`, `dedup_tokens_per_sec`, `total_dedup_tokens`, `total_frames`
