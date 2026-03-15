"""Metric tracking for classification, regression, and ordinal label modes."""

import math
from typing import Dict, List, Optional


class MetricTracker:
    """Accumulates predictions and targets across batches, then computes
    mode-specific metrics.

    Supported label_modes:
        - 'classification': exact_accuracy, within_1_accuracy
        - 'regression': mae, rmse, within_20pct, exact_accuracy (alias for within_20pct)
        - 'ordinal': exact_accuracy, within_1_accuracy, rank_mae
    """

    VALID_MODES = ("classification", "regression", "ordinal")

    def __init__(self, label_mode: str) -> None:
        if label_mode not in self.VALID_MODES:
            raise ValueError(
                f"label_mode must be one of {self.VALID_MODES}, got '{label_mode}'"
            )
        self.label_mode = label_mode
        self._preds: List[float] = []
        self._targets: List[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        preds: List[float],
        targets: List[float],
        is_logits: bool = False,
    ) -> None:
        """Accumulate a batch of predictions and targets.

        For ordinal mode with ``is_logits=True``:
            - predicted class = count of logit values > 0
            - true class = sum of binary target values
        """
        if self.label_mode == "ordinal" and is_logits:
            converted_preds = self._ordinal_logits_to_classes(preds)
            converted_targets = self._ordinal_targets_to_classes(targets)
            self._preds.extend(converted_preds)
            self._targets.extend(converted_targets)
        else:
            self._preds.extend(preds)
            self._targets.extend(targets)

    def compute(self) -> Dict[str, float]:
        """Return final metrics dict based on accumulated data."""
        n = len(self._preds)
        if n == 0:
            return self._empty_metrics()

        if self.label_mode == "classification":
            return self._compute_classification()
        elif self.label_mode == "regression":
            return self._compute_regression()
        else:  # ordinal
            return self._compute_ordinal()

    def reset(self) -> None:
        """Clear all accumulated predictions and targets."""
        self._preds.clear()
        self._targets.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ordinal_logits_to_classes(logits: List) -> List[int]:
        """Convert a list of logit vectors to class indices.

        Each element of *logits* is itself a sequence; the predicted class is
        the count of values > 0.
        """
        return [sum(1 for v in sample if v > 0) for sample in logits]

    @staticmethod
    def _ordinal_targets_to_classes(targets: List) -> List[int]:
        """Convert binary ordinal target vectors to class indices.

        Each element is a sequence of 0/1 values; the class is their sum.
        """
        return [int(sum(sample)) for sample in targets]

    # -- metric computation per mode ------------------------------------

    def _compute_classification(self) -> Dict[str, float]:
        n = len(self._preds)
        exact = sum(1 for p, t in zip(self._preds, self._targets) if p == t)
        within_1 = sum(
            1 for p, t in zip(self._preds, self._targets) if abs(p - t) <= 1
        )
        return {
            "exact_accuracy": exact / n * 100.0,
            "within_1_accuracy": within_1 / n * 100.0,
        }

    def _compute_regression(self) -> Dict[str, float]:
        n = len(self._preds)
        abs_errors = [abs(p - t) for p, t in zip(self._preds, self._targets)]
        mae = sum(abs_errors) / n
        rmse = math.sqrt(sum(e ** 2 for e in abs_errors) / n)

        within_20 = sum(
            1
            for p, t in zip(self._preds, self._targets)
            if t == 0 and p == 0 or t != 0 and abs(p - t) / abs(t) <= 0.20
        )
        within_20_pct = within_20 / n * 100.0

        return {
            "mae": mae,
            "rmse": rmse,
            "within_20pct": within_20_pct,
            "exact_accuracy": within_20_pct,  # alias for cross-mode comparison
        }

    def _compute_ordinal(self) -> Dict[str, float]:
        n = len(self._preds)
        exact = sum(1 for p, t in zip(self._preds, self._targets) if p == t)
        within_1 = sum(
            1 for p, t in zip(self._preds, self._targets) if abs(p - t) <= 1
        )
        rank_mae = sum(abs(p - t) for p, t in zip(self._preds, self._targets)) / n
        return {
            "exact_accuracy": exact / n * 100.0,
            "within_1_accuracy": within_1 / n * 100.0,
            "rank_mae": rank_mae,
        }

    def _empty_metrics(self) -> Dict[str, float]:
        """Return zeroed-out metrics when no data has been accumulated."""
        if self.label_mode == "classification":
            return {"exact_accuracy": 0.0, "within_1_accuracy": 0.0}
        elif self.label_mode == "regression":
            return {"mae": 0.0, "rmse": 0.0, "within_20pct": 0.0, "exact_accuracy": 0.0}
        else:
            return {"exact_accuracy": 0.0, "within_1_accuracy": 0.0, "rank_mae": 0.0}
