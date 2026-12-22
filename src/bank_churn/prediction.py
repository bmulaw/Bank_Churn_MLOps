"""Inference only: parse with the contract, score with a loaded pipeline. Never fits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bundle import Bundle
from .evaluation import positive_scores


def predict_scores(bundle: Bundle, df: pd.DataFrame) -> np.ndarray:
    """Positive-class (churn) probabilities for raw customer records."""
    X = bundle.contract.parse_features(df)
    return positive_scores(bundle.pipeline, X, bundle.info["positive_class"])


def predict_frame(bundle: Bundle, df: pd.DataFrame) -> pd.DataFrame:
    """Scores and thresholded labels; index is preserved, ``customer_id`` kept if present."""
    scores = predict_scores(bundle, df)
    out = pd.DataFrame(
        {
            "churn_probability": scores,
            "churn_prediction": (scores >= bundle.threshold).astype(int),
        },
        index=df.index,
    )
    id_col = bundle.contract.id_column
    if id_col in df.columns:
        out.insert(0, id_col, df[id_col])
    out.attrs["model_version"] = bundle.model_version
    return out
