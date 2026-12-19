import pandas as pd
import pytest

from bank_churn import dataset
from bank_churn.provenance import sha256_file


def write_csv(path, contract, n=4):
    cols = {c: [1] * n for c in contract.training_columns}
    cols["country"] = ["France"] * n
    cols["gender"] = ["Male"] * n
    pd.DataFrame(cols).to_csv(path, index=False)


def test_load_raw_returns_untouched_frame(tmp_path, contract):
    p = tmp_path / "d.csv"
    write_csv(p, contract)
    df = dataset.load_raw(p, contract)
    assert len(df) == 4
    assert set(contract.training_columns) <= set(df.columns)


def test_load_raw_missing_file_has_actionable_message(tmp_path, contract):
    with pytest.raises(FileNotFoundError, match="data_source.md"):
        dataset.load_raw(tmp_path / "nope.csv", contract)


def test_load_raw_rejects_empty_file(tmp_path, contract):
    p = tmp_path / "e.csv"
    p.write_text(",".join(contract.training_columns) + "\n")
    with pytest.raises(ValueError, match="no rows"):
        dataset.load_raw(p, contract)


def test_load_raw_rejects_missing_columns(tmp_path, contract):
    p = tmp_path / "m.csv"
    pd.DataFrame({"customer_id": [1], "churn": [0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing required column"):
        dataset.load_raw(p, contract)


def test_load_raw_does_not_modify_the_file(tmp_path, contract):
    p = tmp_path / "d.csv"
    write_csv(p, contract)
    before = sha256_file(p)
    dataset.load_raw(p, contract)
    assert sha256_file(p) == before


def test_verify_sha256_accepts_matching_and_missing_expectation(tmp_path, contract):
    p = tmp_path / "d.csv"
    write_csv(p, contract)
    h = sha256_file(p)
    assert dataset.verify_sha256(p, h) == h
    assert dataset.verify_sha256(p, h.upper()) == h
    assert dataset.verify_sha256(p, None) == h


def test_verify_sha256_rejects_changed_data(tmp_path, contract):
    p = tmp_path / "d.csv"
    write_csv(p, contract)
    h = sha256_file(p)
    p.write_text(p.read_text() + "\n")
    with pytest.raises(dataset.DataIntegrityError, match="immutable"):
        dataset.verify_sha256(p, h)
