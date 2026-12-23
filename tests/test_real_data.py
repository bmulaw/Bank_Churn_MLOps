"""Checks on the real CSV. Skipped automatically when the file is not present (it is not in Git)."""

import pytest

from bank_churn import training
from bank_churn.config import TrainConfig
from bank_churn.provenance import sha256_file

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
CSV = REPO / "data" / "raw" / "Bank_Customer_Churn_Prediction.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="raw CSV not present (not tracked in Git)")


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    import json

    raw = json.loads((REPO / "configs" / "train.json").read_text())
    out = tmp_path_factory.mktemp("real")
    raw["paths"] = {k: str(out / k) for k in ("reports_dir", "models_dir", "processed_dir")}
    return TrainConfig.from_dict(raw, root=REPO)


def test_raw_csv_matches_the_recorded_sha256(config):
    assert sha256_file(CSV) == config.expected_sha256


def test_real_split_is_6000_2000_2000_and_disjoint(config):
    p = training.prepare_data(config)
    assert p.split.counts() == {"train": 6000, "valid": 2000, "test": 2000}
    ids = [set(p.split.frame(n).customer_id) for n in ("train", "valid", "test")]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for n in ("train", "valid", "test"):
        assert abs(p.split.frame(n).churn.mean() - 0.2037) < 0.005


def test_real_comparison_selects_a_learned_model_that_beats_the_baseline(config):
    p = training.prepare_data(config)
    results = training.run_comparison(config, p)
    decision = training.select_best(results, config)
    by = {r.name: r.metrics["average_precision"] for r in results}
    assert decision["selected"] != "dummy_baseline"
    assert by[decision["selected"]] > by["dummy_baseline"] + 0.3
    assert by["dummy_baseline"] == pytest.approx(0.2037, abs=0.01)  # prevalence
