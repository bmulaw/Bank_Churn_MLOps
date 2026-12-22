"""Shared test helpers (importable as ``helpers`` thanks to pytest's rootdir handling)."""

import copy
import json
from pathlib import Path

from bank_churn.config import TrainConfig
from bank_churn.provenance import sha256_file
from bank_churn.synthetic import make_bank_customers

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "feature_contract.json"


def make_test_config(tmp_path: Path, n: int = 800, seed: int = 5) -> TrainConfig:
    raw = json.loads((REPO_ROOT / "configs" / "train.json").read_text())
    raw = copy.deepcopy(raw)
    csv = tmp_path / "data" / "raw" / "bank.csv"
    csv.parent.mkdir(parents=True)
    make_bank_customers(n, seed=seed).to_csv(csv, index=False)
    raw["contract_path"] = str(CONTRACT_PATH)
    raw["data"] = {"path": str(csv), "expected_sha256": sha256_file(csv)}
    raw["paths"] = {
        "reports_dir": str(tmp_path / "reports"),
        "models_dir": str(tmp_path / "models"),
        "processed_dir": str(tmp_path / "processed"),
    }
    for m in raw["models"]:  # keep the tests fast
        if m["type"] == "random_forest":
            m["params"].update(n_estimators=20)
        if m["type"] == "hist_gradient_boosting":
            m["params"].update(max_iter=30)
    raw["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    raw["mlflow"]["experiment"] = "test-bank-churn"
    (tmp_path / "train.json").write_text(json.dumps(raw), encoding="utf-8")
    return TrainConfig.from_dict(raw, root=tmp_path)
