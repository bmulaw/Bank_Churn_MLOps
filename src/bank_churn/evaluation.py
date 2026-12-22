"""Metric definitions shared by every candidate (same definitions, same threshold)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SCALAR_METRICS = ("average_precision", "precision", "recall", "f1", "accuracy", "roc_auc")


def positive_class_index(classes, positive_class: int = 1) -> int:
    """Column of ``predict_proba`` belonging to the positive class (never assumed)."""
    classes = list(classes)
    if positive_class not in classes:
        raise ValueError(f"positive class {positive_class} not in estimator classes {classes}")
    return classes.index(positive_class)


def positive_scores(pipeline, X: pd.DataFrame, positive_class: int = 1) -> np.ndarray:
    """Continuous positive-class probability scores."""
    idx = positive_class_index(pipeline.classes_, positive_class)
    return pipeline.predict_proba(X)[:, idx]


def evaluate(
    pipeline, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5, positive_class: int = 1
) -> dict[str, Any]:
    """Average precision from scores; precision/recall/F1/accuracy at ``score >= threshold``."""
    scores = positive_scores(pipeline, X, positive_class)
    y_arr = np.asarray(y)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_arr)) == 2
    return {
        "average_precision": float(average_precision_score(y_arr, scores)),
        "precision": float(precision_score(y_arr, pred, zero_division=0)),
        "recall": float(recall_score(y_arr, pred, zero_division=0)),
        "f1": float(f1_score(y_arr, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_arr, pred)),
        "roc_auc": float(roc_auc_score(y_arr, scores)) if both else float("nan"),
        "threshold": float(threshold),
        "n": len(y_arr),
        "positive_rate": float(y_arr.mean()),
        "predicted_positive_rate": float(pred.mean()),
        "confusion_matrix": {
            "labels": [0, 1],
            "positive_class": positive_class,
            "layout": "rows = true class, columns = predicted class",
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
    }


def scalar_metrics(result: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Only the numeric metrics (for MLflow ``log_metrics``), with an optional name prefix."""
    return {f"{prefix}{k}": float(result[k]) for k in SCALAR_METRICS if k in result}
