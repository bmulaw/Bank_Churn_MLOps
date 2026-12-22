import numpy as np
import pandas as pd
import pytest

from bank_churn.evaluation import (
    evaluate,
    positive_class_index,
    positive_scores,
    scalar_metrics,
)


class FakePipe:
    """Predicts fixed probabilities; classes_ order is configurable to test column lookup."""

    def __init__(self, p_pos, classes=(0, 1)):
        self.p_pos = np.asarray(p_pos, dtype=float)
        self.classes_ = np.asarray(classes)

    def predict_proba(self, X):
        cols = {0: 1 - self.p_pos, 1: self.p_pos}
        return np.column_stack([cols[c] for c in self.classes_])


X = pd.DataFrame({"a": range(6)})
Y = pd.Series([0, 0, 0, 1, 1, 1])


def test_positive_class_index_follows_classes_order():
    assert positive_class_index([0, 1]) == 1
    assert positive_class_index([1, 0]) == 0
    with pytest.raises(ValueError, match="not in estimator classes"):
        positive_class_index([0, 2], positive_class=1)


def test_scores_use_the_positive_column_even_if_classes_are_reversed():
    p = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    np.testing.assert_allclose(positive_scores(FakePipe(p, (0, 1)), X), p)
    np.testing.assert_allclose(positive_scores(FakePipe(p, (1, 0)), X), p)


def test_perfect_ranking_gives_ap_one_and_correct_counts():
    r = evaluate(FakePipe([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]), X, Y, threshold=0.5)
    assert r["average_precision"] == pytest.approx(1.0)
    assert r["precision"] == r["recall"] == r["f1"] == r["accuracy"] == 1.0
    assert r["confusion_matrix"]["matrix"] == [[3, 0], [0, 3]]


def test_threshold_changes_class_metrics_but_not_average_precision():
    p = [0.1, 0.2, 0.45, 0.55, 0.8, 0.9]
    low, high = evaluate(FakePipe(p), X, Y, 0.3), evaluate(FakePipe(p), X, Y, 0.85)
    assert low["average_precision"] == pytest.approx(high["average_precision"])
    assert low["recall"] > high["recall"]
    assert high["confusion_matrix"]["matrix"] == [[3, 0], [2, 1]]


def test_confusion_matrix_is_explicitly_labelled():
    cm = evaluate(FakePipe([0.9] * 6), X, Y)["confusion_matrix"]
    assert cm["labels"] == [0, 1] and cm["positive_class"] == 1
    assert cm["matrix"] == [[0, 3], [0, 3]]
    assert "rows = true" in cm["layout"]


def test_no_positive_predictions_gives_zero_not_error():
    r = evaluate(FakePipe([0.1] * 6), X, Y)
    assert r["precision"] == 0.0 and r["recall"] == 0.0 and r["f1"] == 0.0


def test_constant_scores_give_prevalence_as_ap():
    r = evaluate(FakePipe([0.0] * 6), X, Y)
    assert r["average_precision"] == pytest.approx(0.5)


def test_single_class_validation_gives_nan_auc_not_crash():
    r = evaluate(FakePipe([0.2, 0.6]), X.head(2), pd.Series([1, 1]))
    assert np.isnan(r["roc_auc"])


def test_scalar_metrics_prefix_and_types():
    r = evaluate(FakePipe([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]), X, Y)
    s = scalar_metrics(r, prefix="val_")
    assert {"val_average_precision", "val_precision", "val_recall", "val_f1"} <= set(s)
    assert all(isinstance(v, float) for v in s.values())
