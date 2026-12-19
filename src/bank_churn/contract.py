"""Feature contract: the single source of truth shared by training, tests and serving.

The contract answers four questions for every consumer which columns exist, what type each has, what happens to nulls, and which
class is positive. It is loaded from ``configs/feature_contract.json``.

Design rule: *parsing* (strings -> numbers, blank -> null, bounds) is stateless and lives
here; *learned* preprocessing (median, scaler, one-hot) lives inside the sklearn Pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("numeric", "categorical", "binary")


class ContractError(ValueError):
    """The data violates the feature contract (schema or type problem)."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str
    min: float | None = None
    max: float | None = None
    known_values: tuple[str, ...] = ()
    nullable: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "nullable": self.nullable}
        if self.min is not None:
            out["min"] = self.min
        if self.max is not None:
            out["max"] = self.max
        if self.known_values:
            out["known_values"] = list(self.known_values)
        return out


@dataclass(frozen=True)
class FeatureContract:
    version: str
    dataset_name: str
    id_column: str
    target_column: str
    positive_class: int
    target_mapping: dict[str, int]
    features: tuple[FeatureSpec, ...]
    null_policy: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    # ------------------------------------------------------------------ views
    def _names(self, kind: str) -> list[str]:
        return [f.name for f in self.features if f.kind == kind]

    @property
    def numeric_features(self) -> list[str]:
        return self._names("numeric")

    @property
    def categorical_features(self) -> list[str]:
        return self._names("categorical")

    @property
    def binary_features(self) -> list[str]:
        return self._names("binary")

    @property
    def feature_columns(self) -> list[str]:
        """Model input columns in canonical order (numeric, categorical, binary)."""
        return self.numeric_features + self.categorical_features + self.binary_features

    @property
    def training_columns(self) -> list[str]:
        return [self.id_column, self.target_column, *self.feature_columns]

    def spec(self, name: str) -> FeatureSpec:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)

    # ---------------------------------------------------------------- (de)ser
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FeatureContract:
        features: list[FeatureSpec] = []
        for kind in KINDS:
            for item in raw.get("features", {}).get(kind, []):
                features.append(
                    FeatureSpec(
                        name=item["name"],
                        kind=kind,
                        min=item.get("min"),
                        max=item.get("max"),
                        known_values=tuple(item.get("known_values", ())),
                        nullable=bool(item.get("nullable", True)),
                    )
                )
        target = raw["target"]
        contract = cls(
            version=str(raw["contract_version"]),
            dataset_name=str(raw["dataset_name"]),
            id_column=str(raw["id_column"]),
            target_column=str(target["column"]),
            positive_class=int(target["positive_class"]),
            target_mapping={str(k): int(v) for k, v in target["mapping"].items()},
            features=tuple(features),
            null_policy=dict(raw.get("null_policy", {})),
            notes=tuple(raw.get("notes", ())),
        )
        contract._validate_definition()
        return contract

    @classmethod
    def load(cls, path: str | Path) -> FeatureContract:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.version,
            "dataset_name": self.dataset_name,
            "id_column": self.id_column,
            "target": {
                "column": self.target_column,
                "positive_class": self.positive_class,
                "mapping": dict(self.target_mapping),
            },
            "features": {
                kind: [f.to_dict() for f in self.features if f.kind == kind] for kind in KINDS
            },
            "feature_columns": self.feature_columns,
            "null_policy": dict(self.null_policy),
            "notes": list(self.notes),
        }

    def _validate_definition(self) -> None:
        names = [f.name for f in self.features]
        if not names:
            raise ContractError("contract defines no features")
        if len(set(names)) != len(names):
            raise ContractError("duplicate feature names in contract")
        if self.id_column in names or self.target_column in names:
            raise ContractError("id and target columns must never be model features")
        if self.id_column == self.target_column:
            raise ContractError("id column and target column must differ")
        if self.positive_class not in self.target_mapping.values():
            raise ContractError("positive_class must be one of the mapped target values")
        if set(self.target_mapping.values()) != {0, 1}:
            raise ContractError("target mapping must produce exactly the classes {0, 1}")

    # ------------------------------------------------------------- validation
    def check_columns(self, df: pd.DataFrame, columns: list[str], what: str) -> None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ContractError(f"{what}: missing required column(s) {missing}")

    def parse_features(self, df: pd.DataFrame, enforce_bounds: bool = True) -> pd.DataFrame:
        """Stateless boundary parsing; returns exactly ``feature_columns`` in order.

        - a missing *column* raises ContractError (visible failure, never a silent default)
        - blank / whitespace-only values become null; malformed non-blank text raises
        - values outside the documented bounds raise (impossible values are not "missing")
        - unknown categories are *not* rejected here (handled by the encoder policy)
        """
        self.check_columns(df, self.feature_columns, "features")
        out = pd.DataFrame(index=df.index)
        for spec in self.features:
            col = df[spec.name]
            if spec.kind == "categorical":
                parsed = _parse_categorical(col)
            else:
                parsed = _parse_numeric(col, spec)
                if spec.kind == "binary":
                    bad = parsed.dropna()[~parsed.dropna().isin([0.0, 1.0])]
                    if len(bad):
                        raise ContractError(
                            f"column '{spec.name}' must be 0/1, got {sorted(set(bad))[:5]}"
                        )
                elif enforce_bounds:
                    _check_bounds(parsed, spec)
            if not spec.nullable and parsed.isna().any():
                raise ContractError(f"column '{spec.name}' is not nullable but contains nulls")
            out[spec.name] = parsed
        return out[self.feature_columns]

    def encode_target(self, series: pd.Series) -> pd.Series:
        """Map raw target labels to {0, 1}; unmapped labels raise."""
        if series.isna().all():
            raise ContractError("Target has missing values")
        if pd.api.types.is_float_dtype(series):
            if not (series % 1 == 0).all():
                raise ContractError("target '{self.target_column}' contains non-integer values")
            series = series.astype("int64")
        keys = series.astype("string").str.strip()
        mapped = keys.map(self.target_mapping)
        if mapped.isna().any():
            unknown = sorted(set(keys[mapped.isna()].dropna()))[:5]
            raise ContractError(f"target '{self.target_column}' has unmapped labels {unknown}")
        return mapped.astype("int64").rename(self.target_column)


# ---------------------------------------------------------------- parsers
def _parse_numeric(col: pd.Series, spec: FeatureSpec) -> pd.Series:
    if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
        parsed = col.astype("float64")
    else:
        text = col.astype("string").str.strip()
        text = text.mask(text == "", pd.NA)  # blank / whitespace-only -> null
        try:
            parsed = pd.to_numeric(text, errors="raise").astype("float64")
        except (ValueError, TypeError) as exc:
            numeric = pd.to_numeric(text, errors="coerce")
            bad = sorted(set(text[numeric.isna() & text.notna()]))[:5]
            raise ContractError(
                f"column '{spec.name}' has non-numeric value(s) {bad}"
            ) from exc
    if np.isinf(parsed.to_numpy(dtype="float64", na_value=np.nan)).any():
        raise ContractError(f"column '{spec.name}' contains infinite values")
    return parsed


def _parse_categorical(col: pd.Series) -> pd.Series:
    text = col.astype("string").str.strip()
    text = text.mask(text == "", pd.NA)
    return text.astype("object").where(text.notna(), np.nan)


def _check_bounds(parsed: pd.Series, spec: FeatureSpec) -> None:
    valid = parsed.dropna()
    if spec.min is not None and (valid < spec.min).any():
        raise ContractError(f"column '{spec.name}' has value(s) below minimum {spec.min}")
    if spec.max is not None and (valid > spec.max).any():
        raise ContractError(f"column '{spec.name}' has value(s) above maximum {spec.max}")
