from pathlib import Path

import pytest
from helpers import make_test_config

from bank_churn.config import TrainConfig
from bank_churn.contract import FeatureContract

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "feature_contract.json"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def contract() -> FeatureContract:
    return FeatureContract.load(CONTRACT_PATH)


@pytest.fixture()
def bank_config(tmp_path) -> TrainConfig:
    return make_test_config(tmp_path)


@pytest.fixture()
def config_file(bank_config, tmp_path) -> Path:
    """Path of the JSON written next to the synthetic project (for CLI tests)."""
    return tmp_path / "train.json"
