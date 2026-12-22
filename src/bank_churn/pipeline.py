"""Unfitted sklearn Pipelines: ColumnTransformer (3 branches) + classifier.

Builders only *construct* objects. They never read data and never fit. All learned
statistics (median, scale, categories, most-frequent) come from ``fit`` on training data.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ConfigError, ModelSpec
from .contract import FeatureContract

MISSING_CATEGORY = "__missing__"

CLASSIFIERS: dict[str, type[BaseEstimator]] = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}


def build_preprocessor(contract: FeatureContract) -> ColumnTransformer:
    """Fresh preprocessing: numeric / categorical / binary branches, other columns dropped."""
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])
    return ColumnTransformer(
        [
            ("num", numeric, contract.numeric_features),
            ("cat", categorical, contract.categorical_features),
            ("bin", binary, contract.binary_features),
        ],
        remainder="drop",
    )


def make_classifier(spec: ModelSpec, seed: int) -> BaseEstimator:
    """Instantiate a classifier from its config entry; the split seed is the default seed."""
    try:
        cls = CLASSIFIERS[spec.type]
    except KeyError as exc:
        raise ConfigError(f"unknown model type '{spec.type}'") from exc
    params = {"random_state": seed, **spec.params}
    try:
        return cls(**params)
    except TypeError as exc:
        raise ConfigError(f"model '{spec.name}': invalid parameters ({exc})") from exc


def build_pipeline(classifier: BaseEstimator, contract: FeatureContract) -> Pipeline:
    """Complete unfitted Pipeline: ``preprocessor`` then ``classifier`` (fresh state each call)."""
    return Pipeline(
        [("preprocessor", build_preprocessor(contract)), ("classifier", classifier)]
    )


def build_candidate(spec: ModelSpec, contract: FeatureContract, seed: int) -> Pipeline:
    return build_pipeline(make_classifier(spec, seed), contract)
