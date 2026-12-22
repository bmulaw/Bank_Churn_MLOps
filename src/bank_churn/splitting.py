"""Reproducible, leak-free train/validation/test allocation by customer ID."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .contract import FeatureContract
from .provenance import sha256_text

SPLITS = ("train", "valid", "test")


class SplitError(ValueError):
    """The data cannot be split safely (duplicate IDs, too few samples, overlap)."""


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    seed: int
    fractions: dict[str, float]
    allocation: pd.DataFrame  # columns: customer id, split

    def frame(self, name: str) -> pd.DataFrame:
        return getattr(self, name)

    def counts(self) -> dict[str, int]:
        return {name: len(self.frame(name)) for name in SPLITS}

    @property
    def allocation_sha256(self) -> str:
        return allocation_hash(self.allocation)


def allocation_hash(allocation: pd.DataFrame) -> str:
    """Order-independent hash of the customer -> split assignment."""
    canon = allocation.sort_values(allocation.columns[0]).to_csv(index=False, lineterminator="\n")
    return sha256_text(canon)


def assert_disjoint(*frames: pd.DataFrame, id_column: str) -> None:
    seen: set = set()
    for frame in frames:
        ids = set(frame[id_column])
        overlap = seen & ids
        if overlap:
            raise SplitError(f"{len(overlap)} customer id(s) appear in more than one split")
        seen |= ids


def split_by_customer(
    df: pd.DataFrame,
    contract: FeatureContract,
    seed: int,
    fractions: dict[str, float] | None = None,
) -> DataSplit:
    """Stratified train/valid/test split with one row per customer.

    Because every customer appears once, splitting rows is splitting customers; duplicate
    IDs are rejected so a customer can never straddle two splits.
    """
    fractions = fractions or {"train": 0.6, "valid": 0.2, "test": 0.2}
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise SplitError("fractions must sum to 1")
    id_col, target = contract.id_column, contract.target_column
    if df[id_col].duplicated().any():
        raise SplitError(f"duplicate values in '{id_col}': cannot split by customer")
    if df[id_col].isna().any():
        raise SplitError(f"null values in '{id_col}'")
    y = contract.encode_target(df[target])
    if y.value_counts().min() < 3:
        raise SplitError("each class needs at least 3 customers for a stratified 3-way split")

    holdout = fractions["valid"] + fractions["test"]
    train_idx, rest_idx = train_test_split(
        df.index, test_size=holdout, stratify=y, random_state=seed
    )
    valid_idx, test_idx = train_test_split(
        rest_idx,
        test_size=fractions["test"] / holdout,
        stratify=y.loc[rest_idx],
        random_state=seed,
    )
    parts = {
        "train": df.loc[train_idx].sort_index(),
        "valid": df.loc[valid_idx].sort_index(),
        "test": df.loc[test_idx].sort_index(),
    }
    assert_disjoint(*parts.values(), id_column=id_col)
    allocation = pd.concat(
        [pd.DataFrame({id_col: p[id_col].to_numpy(), "split": name}) for name, p in parts.items()],
        ignore_index=True,
    ).sort_values(id_col, ignore_index=True)
    return DataSplit(
        train=parts["train"],
        valid=parts["valid"],
        test=parts["test"],
        seed=seed,
        fractions=dict(fractions),
        allocation=allocation,
    )


def apply_allocation(
    df: pd.DataFrame, allocation: pd.DataFrame, contract: FeatureContract
) -> dict[str, pd.DataFrame]:
    """Re-create the splits of a saved allocation (e.g. for a different machine)."""
    id_col = contract.id_column
    mapping = dict(zip(allocation[id_col], allocation["split"], strict=True))
    missing = set(df[id_col]) - set(mapping)
    if missing:
        raise SplitError(f"{len(missing)} customer(s) have no allocation")
    labels = df[id_col].map(mapping)
    return {name: df[labels == name] for name in SPLITS}
