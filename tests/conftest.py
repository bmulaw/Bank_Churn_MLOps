from pathlib import Path

import pytest

from bank_churn.contract import FeatureContract

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "feature_contract.json"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def contract() -> FeatureContract:
    return FeatureContract.load(CONTRACT_PATH)
