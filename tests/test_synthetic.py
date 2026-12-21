import pytest

from bank_churn.synthetic import make_bank_customers


def test_synthetic_matches_contract_columns(contract):
    df = make_bank_customers(300, seed=1)
    assert set(contract.training_columns) <= set(df.columns)
    contract.parse_features(df)  # does not raise: bounds, binary flags, types all valid


def test_synthetic_is_deterministic_per_seed():
    a, b, c = make_bank_customers(200, 5), make_bank_customers(200, 5), make_bank_customers(200, 6)
    assert a.equals(b)
    assert not a.equals(c)


def test_synthetic_ids_unique_and_start_id_respected():
    df = make_bank_customers(150, seed=0, start_id=42)
    assert df.customer_id.is_unique
    assert df.customer_id.min() == 42


def test_synthetic_churn_rate_is_plausible():
    rate = make_bank_customers(5000, seed=3).churn.mean()
    assert 0.1 < rate < 0.35


def test_synthetic_rejects_tiny_n():
    with pytest.raises(ValueError):
        make_bank_customers(1)
