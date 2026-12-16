"""Reusable training-session safety guards: 3-way speaker disjointness, NaN/Inf fail-fast, and early-stopping/overfit monitor."""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn


class TrainingPoisonedError(RuntimeError):
    """Raised immediately when NaN or Inf values poison tensors, gradients, or weights."""


def assert_three_way_speaker_disjoint(
    train_speakers: Iterable[str | int],
    val_speakers: Iterable[str | int],
    test_speakers: Iterable[str | int],
) -> None:
    """Enforce zero speaker overlap across train, held-out val, and unseen test sets."""
    tr = {str(s) for s in train_speakers}
    va = {str(s) for s in val_speakers}
    te = {str(s) for s in test_speakers}

    tv = sorted(tr & va)
    tt = sorted(tr & te)
    vt = sorted(va & te)
    if tv or tt or vt:
        raise ValueError(
            "3-way speaker disjointness violated! "
            f"train∩val={tv[:5]}, train∩test={tt[:5]}, val∩test={vt[:5]}"
        )


class NaNInfGuard:
    """Fail-fast finiteness guard + GradScaler overflow skip tracker."""

    def __init__(self, output_dir: Path, max_consecutive_scaler_skips: int = 20) -> None:
        self.output_dir = Path(output_dir)
        self.max_consecutive_scaler_skips = int(max_consecutive_scaler_skips)
        self.consecutive_scaler_skips = 0
        self.total_scaler_skips = 0

    def _write_incident_and_raise(
        self,
        step: int,
        stage: str,
        offenders: dict[str, dict[str, int]],
        extra_info: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "step": int(step),
            "stage": stage,
            "offenders": offenders,
            "total_scaler_skips": int(self.total_scaler_skips),
            "consecutive_scaler_skips": int(self.consecutive_scaler_skips),
            "extra_info": extra_info or {},
        }
        report_path = self.output_dir / "nan_incident_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise TrainingPoisonedError(
            f"NaN/Inf detected at step={step} stage={stage}; wrote {report_path}"
        )

    def check_tensors(
        self,
        tensors: dict[str, torch.Tensor | float],
        step: int,
        stage: str,
        extra_info: dict[str, Any] | None = None,
    ) -> None:
        """Check finiteness on named tensors/scalars and halt immediately if poisoned."""
        offenders: dict[str, dict[str, int]] = {}
        for name, val in tensors.items():
            if isinstance(val, torch.Tensor):
                if not bool(torch.isfinite(val).all().item()):
                    offenders[name] = {
                        "nan_count": int(torch.isnan(val).sum().item()),
                        "inf_count": int(torch.isinf(val).sum().item()),
                    }
            else:
                fval = float(val)
                if not math.isfinite(fval):
                    offenders[name] = {
                        "nan_count": 1 if math.isnan(fval) else 0,
                        "inf_count": 1 if math.isinf(fval) else 0,
                    }
        if offenders:
            self._write_incident_and_raise(step, stage, offenders, extra_info)

    def check_grad_norm(self, parameters: Iterable[nn.Parameter], step: int) -> float:
        """Compute total L2 gradient norm across trainable params and halt if non-finite."""
        sq_sum = 0.0
        for p in parameters:
            if p.requires_grad and p.grad is not None:
                if not bool(torch.isfinite(p.grad).all().item()):
                    self._write_incident_and_raise(
                        step,
                        "gradients",
                        {"grad": {"nan_count": int(torch.isnan(p.grad).sum().item()), "inf_count": int(torch.isinf(p.grad).sum().item())}},
                    )
                sq_sum += float(p.grad.detach().float().pow(2).sum().item())
        grad_norm = math.sqrt(sq_sum)
        if not math.isfinite(grad_norm):
            self._write_incident_and_raise(step, "grad_norm", {"grad_norm": {"nan_count": 0, "inf_count": 1}})
        return grad_norm

    def check_model_weights(self, model: nn.Module, step: int) -> None:
        """Check all trainable parameters after an optimizer step."""
        bad: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad and not bool(torch.isfinite(p).all().item()):
                bad[name] = p
        if bad:
            self.check_tensors(bad, step=step, stage="model_weights")

    def record_scaler_step(self, prev_scale: float, new_scale: float, step: int) -> bool:
        """Track GradScaler overflow skips; returns True if step was skipped."""
        if new_scale < prev_scale:
            self.total_scaler_skips += 1
            self.consecutive_scaler_skips += 1
            if self.consecutive_scaler_skips >= self.max_consecutive_scaler_skips:
                self._write_incident_and_raise(
                    step,
                    "grad_scaler_persistent_overflow",
                    {"grad_scale": {"nan_count": 0, "inf_count": self.consecutive_scaler_skips}},
                    {"prev_scale": prev_scale, "new_scale": new_scale},
                )
            return True
        self.consecutive_scaler_skips = 0
        return False


class TrainingHealthMonitor:
    """Validation early-stopping, overfit gap watchdog, and CSV/JSON health history."""

    def __init__(
        self,
        output_dir: Path,
        patience: int = 5,
        min_delta: float = 1e-4,
        overfit_gap_threshold: float = 0.35,
        overfit_patience: int = 2,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.overfit_gap_threshold = float(overfit_gap_threshold)
        self.overfit_patience = int(overfit_patience)

        self.best_val_loss: float = math.inf
        self.best_step: int = 0
        self.prev_val_loss: float | None = None
        self.patience_counter: int = 0
        self.overfit_counter: int = 0
        self.stop_reason: str | None = None
        self.history: list[dict[str, Any]] = []

    def update(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
        val_active_util: float,
        val_norm_perplexity: float,
        lr: float,
        grad_norm: float,
        scaler_skips: int = 0,
    ) -> dict[str, Any]:
        """Record a validation checkpoint and evaluate early-stopping / overfit criteria."""
        overfit_gap = float(val_loss - train_loss)
        is_new_best = val_loss < (self.best_val_loss - self.min_delta)

        if is_new_best:
            self.best_val_loss = float(val_loss)
            self.best_step = int(step)
            self.patience_counter = 0
            self.overfit_counter = 0
        else:
            self.patience_counter += 1
            rising = (self.prev_val_loss is not None) and (val_loss > self.prev_val_loss)
            if overfit_gap > self.overfit_gap_threshold and rising:
                self.overfit_counter += 1
            else:
                self.overfit_counter = 0

        self.prev_val_loss = float(val_loss)

        should_stop = False
        if self.patience_counter >= self.patience:
            should_stop = True
            self.stop_reason = f"early_stopping_patience_{self.patience}"
        elif self.overfit_counter >= self.overfit_patience:
            should_stop = True
            self.stop_reason = f"overfit_watchdog_gap_{overfit_gap:.4f}"

        row = {
            "step": int(step),
            "train_loss": round(float(train_loss), 6),
            "val_loss": round(float(val_loss), 6),
            "overfit_gap": round(overfit_gap, 6),
            "best_val_loss": round(self.best_val_loss, 6),
            "best_step": int(self.best_step),
            "is_new_best": bool(is_new_best),
            "val_active_util": round(float(val_active_util), 4),
            "val_norm_perplexity": round(float(val_norm_perplexity), 4),
            "lr": float(lr),
            "grad_norm": round(float(grad_norm), 4),
            "scaler_skips": int(scaler_skips),
            "patience_counter": int(self.patience_counter),
            "overfit_counter": int(self.overfit_counter),
            "stop_reason": self.stop_reason or "",
        }
        self.history.append(row)
        self._flush()

        return {
            "is_new_best": is_new_best,
            "should_stop": should_stop,
            "stop_reason": self.stop_reason,
            "best_val_loss": self.best_val_loss,
            "best_step": self.best_step,
            "overfit_gap": overfit_gap,
            "patience_counter": self.patience_counter,
        }

    def _flush(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "health_history.json").write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )
        csv_path = self.output_dir / "health_history.csv"
        if self.history:
            fieldnames = list(self.history[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.history)
