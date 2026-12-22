"""Config-driven training: one JSON file defines data, split, metric, models and tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contract import FeatureContract

ALLOWED_METRICS = ("average_precision", "f1", "precision", "recall", "roc_auc")
ALLOWED_MODEL_TYPES = ("dummy", "logistic_regression", "random_forest", "hist_gradient_boosting")


class ConfigError(ValueError):
    """The training configuration is invalid."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainConfig:
    root: Path
    contract_path: str
    data_path: str
    expected_sha256: str | None
    seed: int
    fractions: dict[str, float]
    threshold: float
    primary_metric: str
    tie_tolerance: float
    simplicity_order: tuple[str, ...]
    models: tuple[ModelSpec, ...]
    reports_dir: str
    models_dir: str
    processed_dir: str
    tracking_uri: str
    experiment: str
    registered_model_name: str
    candidate_alias: str
    champion_alias: str
    model_artifact_name: str
    retrain_default_model_type: str
    new_data_valid_fraction: float
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------- resolving
    def path(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else self.root / p

    @property
    def data_file(self) -> Path:
        return self.path(self.data_path)

    @property
    def reports(self) -> Path:
        return self.path(self.reports_dir)

    @property
    def models_path(self) -> Path:
        return self.path(self.models_dir)

    @property
    def processed(self) -> Path:
        return self.path(self.processed_dir)

    def load_contract(self) -> FeatureContract:
        return FeatureContract.load(self.path(self.contract_path))

    def model(self, name: str) -> ModelSpec:
        for m in self.models:
            if m.name == name:
                return m
        raise ConfigError(f"model '{name}' is not defined in the config")

    # --------------------------------------------------------------- loading
    @classmethod
    def from_dict(cls, raw: dict[str, Any], root: str | Path = ".") -> TrainConfig:
        try:
            split = raw["split"]
            ev = raw["evaluation"]
            sel = raw["selection"]
            ml = raw["mlflow"]
            rt = raw.get("retrain", {})
            paths = raw["paths"]
            cfg = cls(
                root=Path(root).resolve(),
                contract_path=raw["contract_path"],
                data_path=raw["data"]["path"],
                expected_sha256=raw["data"].get("expected_sha256"),
                seed=int(split["seed"]),
                fractions={k: float(split[k]) for k in ("train", "valid", "test")},
                threshold=float(ev["threshold"]),
                primary_metric=str(ev["primary_metric"]),
                tie_tolerance=float(sel.get("tie_tolerance", 0.0)),
                simplicity_order=tuple(sel.get("simplicity_order", ())),
                models=tuple(
                    ModelSpec(m["name"], m["type"], dict(m.get("params", {})))
                    for m in raw["models"]
                ),
                reports_dir=paths["reports_dir"],
                models_dir=paths["models_dir"],
                processed_dir=paths["processed_dir"],
                tracking_uri=ml["tracking_uri"],
                experiment=ml["experiment"],
                registered_model_name=ml["registered_model_name"],
                candidate_alias=ml.get("candidate_alias", "candidate"),
                champion_alias=ml.get("champion_alias", "champion"),
                model_artifact_name=ml.get("model_artifact_name", "churn_pipeline"),
                retrain_default_model_type=rt.get("default_model_type", "hist_gradient_boosting"),
                new_data_valid_fraction=float(rt.get("new_data_valid_fraction", 0.3)),
                raw=raw,
            )
        except KeyError as exc:
            raise ConfigError(f"missing config key: {exc}") from exc
        cfg._validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> TrainConfig:
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls.from_dict(raw, root if root is not None else Path.cwd())

    def _validate(self) -> None:
        if abs(sum(self.fractions.values()) - 1.0) > 1e-9 or min(self.fractions.values()) <= 0:
            raise ConfigError("split fractions must be positive and sum to 1")
        if not 0.0 < self.threshold < 1.0:
            raise ConfigError("threshold must be strictly between 0 and 1")
        if self.primary_metric not in ALLOWED_METRICS:
            raise ConfigError(f"primary_metric must be one of {ALLOWED_METRICS}")
        if self.tie_tolerance < 0:
            raise ConfigError("tie_tolerance must be >= 0")
        if not 0.0 < self.new_data_valid_fraction < 1.0:
            raise ConfigError("new_data_valid_fraction must be strictly between 0 and 1")
        names = [m.name for m in self.models]
        if len(set(names)) != len(names):
            raise ConfigError("model names must be unique")
        for m in self.models:
            if m.type not in ALLOWED_MODEL_TYPES:
                raise ConfigError(f"model '{m.name}': unknown type '{m.type}'")
        unknown = [n for n in self.simplicity_order if n not in names]
        if unknown:
            raise ConfigError(f"simplicity_order mentions undefined model(s) {unknown}")
        if not any(m.type != "dummy" for m in self.models):
            raise ConfigError("at least one learned (non-dummy) model is required")
