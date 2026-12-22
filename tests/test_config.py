import copy
import json

import pytest

from bank_churn.config import ConfigError, TrainConfig


@pytest.fixture()
def raw(repo_root):
    return json.loads((repo_root / "configs" / "train.json").read_text())


def test_project_config_loads_and_meets_tp02_requirements(repo_root):
    cfg = TrainConfig.load(repo_root / "configs" / "train.json", root=repo_root)
    learned = [m for m in cfg.models if m.type != "dummy"]
    baselines = [m for m in cfg.models if m.type == "dummy"]
    assert len(learned) >= 3 and len(baselines) == 1
    assert cfg.primary_metric == "average_precision"
    assert cfg.fractions == {"train": 0.6, "valid": 0.2, "test": 0.2}
    assert cfg.load_contract().target_column == "churn"


def test_paths_resolve_against_root(repo_root, raw):
    cfg = TrainConfig.from_dict(raw, root=repo_root)
    assert cfg.data_file == repo_root / "data/raw/Bank_Customer_Churn_Prediction.csv"
    assert cfg.reports == repo_root / "reports"


def test_absolute_paths_are_left_alone(repo_root, raw, tmp_path):
    raw = copy.deepcopy(raw)
    raw["paths"]["reports_dir"] = str(tmp_path)
    assert TrainConfig.from_dict(raw, root=repo_root).reports == tmp_path


def test_model_lookup(repo_root, raw):
    cfg = TrainConfig.from_dict(raw, root=repo_root)
    assert cfg.model("logistic_regression").type == "logistic_regression"
    with pytest.raises(ConfigError):
        cfg.model("nope")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r["split"].update(train=0.7), "sum to 1"),
        (lambda r: r["split"].update(valid=0.0, train=0.8), "positive"),
        (lambda r: r["evaluation"].update(threshold=1.0), "threshold"),
        (lambda r: r["evaluation"].update(primary_metric="accuracy"), "primary_metric"),
        (lambda r: r["selection"].update(tie_tolerance=-1), "tie_tolerance"),
        (lambda r: r["models"].append(dict(r["models"][1])), "unique"),
        (lambda r: r["models"][1].update(type="svm"), "unknown type"),
        (lambda r: r["selection"].update(simplicity_order=["ghost"]), "undefined"),
        (lambda r: r["retrain"].update(new_data_valid_fraction=1.5), "new_data_valid_fraction"),
    ],
)
def test_invalid_configs_are_rejected(repo_root, raw, mutate, message):
    raw = copy.deepcopy(raw)
    mutate(raw)
    with pytest.raises(ConfigError, match=message):
        TrainConfig.from_dict(raw, root=repo_root)


def test_missing_key_is_reported(repo_root, raw):
    raw = copy.deepcopy(raw)
    del raw["mlflow"]
    with pytest.raises(ConfigError, match="missing config key"):
        TrainConfig.from_dict(raw, root=repo_root)


def test_config_needs_a_learned_model(repo_root, raw):
    raw = copy.deepcopy(raw)
    raw["models"] = [m for m in raw["models"] if m["type"] == "dummy"]
    raw["selection"]["simplicity_order"] = []
    with pytest.raises(ConfigError, match="learned"):
        TrainConfig.from_dict(raw, root=repo_root)
