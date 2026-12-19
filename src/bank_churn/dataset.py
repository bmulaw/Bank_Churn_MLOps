"""Reading the raw CSV and verifying it is the file we think it is."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .contract import FeatureContract
from .provenance import sha256_file


class DataIntegrityError(RuntimeError):
    """The raw file does not match its recorded SHA-256."""


def verify_sha256(path: str | Path, expected: str | None) -> str:
    """Return the file hash; raise if an expected hash is given and differs."""
    actual = sha256_file(path)
    if expected and actual != expected.lower():
        raise DataIntegrityError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}. "
            "The raw CSV is immutable; restore the original file."
        )
    return actual


def load_raw(path: str | Path, contract: FeatureContract) -> pd.DataFrame:
    """Read the CSV without cleaning; checks only that the contract's columns exist.

    Nothing is dropped, imputed or re-typed here: stateless parsing happens in
    ``contract.parse_features`` and learned preprocessing inside the sklearn Pipeline.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the original CSV there (it is not stored in Git); "
            "see references/data_source.md."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} contains no rows")
    contract.check_columns(df, contract.training_columns, "raw data")
    return df
