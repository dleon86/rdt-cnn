"""Tests for MetricTracker across all three label modes."""

import math
import pytest

from v2.training.metrics import MetricTracker


# ── Classification ────────────────────────────────────────────────────

class TestClassificationMetrics:
    def test_exact_and_within_1_accuracy(self):
        tracker = MetricTracker("classification")
        tracker.update(preds=[0, 1, 2, 3, 4], targets=[0, 1, 3, 3, 6])
        metrics = tracker.compute()

        # Exact matches: (0,0), (1,1), (3,3) → 3/5 = 60%
        assert metrics["exact_accuracy"] == pytest.approx(60.0)
        # Within-1 matches: above 3 + (2,3) diff=1 → 4/5 = 80%
        assert metrics["within_1_accuracy"] == pytest.approx(80.0)


# ── Regression ────────────────────────────────────────────────────────

class TestRegressionMetrics:
    def test_mae_and_rmse(self):
        tracker = MetricTracker("regression")
        tracker.update(preds=[1.0, 2.0, 3.0], targets=[1.0, 2.5, 3.0])
        metrics = tracker.compute()

        # Errors: 0.0, 0.5, 0.0 → MAE = 0.5/3 ≈ 0.1667
        assert metrics["mae"] == pytest.approx(0.5 / 3, abs=1e-4)

        # RMSE = sqrt((0 + 0.25 + 0) / 3) ≈ 0.2887
        assert metrics["rmse"] == pytest.approx(math.sqrt(0.25 / 3), abs=1e-4)


# ── Ordinal ───────────────────────────────────────────────────────────

class TestOrdinalMetrics:
    def test_ordinal_from_logits(self):
        tracker = MetricTracker("ordinal")

        # 3 samples, each with 4 ordinal logits
        # Sample 0: logits [2, 1, -1, -2] → 2 positives → class 2
        # Sample 1: logits [3, 2, 1, -1]  → 3 positives → class 3
        # Sample 2: logits [-1, -2, -3, -4] → 0 positives → class 0
        logits = [[2, 1, -1, -2], [3, 2, 1, -1], [-1, -2, -3, -4]]
        # Targets as binary vectors: classes 2, 3, 0
        targets = [[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]]

        tracker.update(preds=logits, targets=targets, is_logits=True)
        metrics = tracker.compute()

        # All three should match exactly → 100%
        assert metrics["exact_accuracy"] == pytest.approx(100.0)
        assert metrics["within_1_accuracy"] == pytest.approx(100.0)
        assert metrics["rank_mae"] == pytest.approx(0.0)


# ── Reset ─────────────────────────────────────────────────────────────

class TestReset:
    @pytest.mark.parametrize("mode", ["classification", "regression", "ordinal"])
    def test_reset_zeroes_metrics(self, mode):
        tracker = MetricTracker(mode)
        tracker.update(preds=[1, 2], targets=[1, 2])
        tracker.reset()
        metrics = tracker.compute()

        # All values should be 0 after reset
        for value in metrics.values():
            assert value == 0.0
