"""Phase 1B Baseline 3: Frozen WavLM-base+ (Layer 11) + Disjoint Hard k-means."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoFeatureExtractor, WavLMModel

from phase1_common import ROOT_DIR, run_50hz_encoder_kmeans_pipeline

LOCAL_WAVLM_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "models" / "wavlm-base-plus"
CACHE_DIR = ROOT_DIR / "outputs" / "phase1" / "cache" / "wavlm_l11"
RESULTS_JSON_PATH = ROOT_DIR / "outputs" / "phase1" / "wavlm_l11_kmeans_results.json"


def load_wavlm(device: str) -> tuple[AutoFeatureExtractor, WavLMModel]:
    """Load frozen WavLM-base+ feature extractor and model onto target device."""
    local_ok = (LOCAL_WAVLM_DIR / "pytorch_model.bin").exists()
    source = str(LOCAL_WAVLM_DIR) if local_ok else "microsoft/wavlm-base-plus"
    feat_extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=local_ok)
    model = WavLMModel.from_pretrained(
        source,
        output_hidden_states=True,
        local_files_only=local_ok,
    )
    model.to(device)
    model.eval()
    return feat_extractor, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1B WavLM-L11 + k-means baseline")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-utterance smoke & timing test")
    args = parser.parse_args()
    run_50hz_encoder_kmeans_pipeline(
        model_name="microsoft/wavlm-base-plus",
        layer_idx=11,
        load_fn=load_wavlm,
        cache_dir=CACHE_DIR,
        results_json_path=RESULTS_JSON_PATH,
        tag="WAVLM_L11",
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
