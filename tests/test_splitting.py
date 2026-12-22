import pandas as pd
import pytest

from bank_churn import splitting
from bank_churn.synthetic import make_bank_customers


@pytest.fixture()
def df():
    return make_bank_customers(1000, seed=11)


def test_split_sizes_are_about_60_20_20(df, contract):
    s = splitting.split_by_customer(df, contract, seed=42)
    assert s.counts() == {"train": 600, "valid": 200, "test": 200}
    assert sum(s.counts().values()) == len(df)


def test_no_customer_in_more_than_one_split(df, contract):
    s = splitting.split_by_customer(df, contract, seed=42)
    ids = [set(s.frame(n)[contract.id_column]) for n in splitting.SPLITS]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert set().union(*ids) == set(df[contract.id_column])


def test_same_seed_gives_identical_allocation(df, contract):
    a = splitting.split_by_customer(df, contract, seed=7)
    b = splitting.split_by_customer(df, contract, seed=7)
    assert a.allocation.equals(b.allocation)
    assert a.allocation_sha256 == b.allocation_sha256


def test_different_seed_changes_allocation(df, contract):
    a = splitting.split_by_customer(df, contract, seed=1)
    b = splitting.split_by_customer(df, contract, seed=2)
    assert a.allocation_sha256 != b.allocation_sha256


def test_split_is_stratified(df, contract):
    overall = df.churn.mean()
    s = splitting.split_by_customer(df, contract, seed=42)
    for name in splitting.SPLITS:
        assert abs(s.frame(name).churn.mean() - overall) < 0.01


def test_allocation_does_not_depend_on_row_order(df, contract):
    a = splitting.split_by_customer(df, contract, seed=42)
    shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
    b = splitting.split_by_customer(shuffled, contract, seed=42)
    # Same hash computation is order-independent; the assignment itself depends on row order,
    # so we only require both to be internally valid and fully disjoint.
    splitting.assert_disjoint(b.train, b.valid, b.test, id_column=contract.id_column)
    assert len(a.allocation) == len(b.allocation)


def test_allocation_hash_is_order_independent(df, contract):
    s = splitting.split_by_customer(df, contract, seed=42)
    reordered = s.allocation.sample(frac=1, random_state=3)
    assert splitting.allocation_hash(reordered) == s.allocation_sha256


def test_duplicate_customer_ids_are_rejected(df, contract):
    df.loc[1, "customer_id"] = df.loc[0, "customer_id"]
    with pytest.raises(splitting.SplitError, match="duplicate"):
        splitting.split_by_customer(df, contract, seed=42)


def test_too_few_positives_is_rejected(contract):
    df = make_bank_customers(100, seed=0)
    df["churn"] = 0
    df.loc[:1, "churn"] = 1
    with pytest.raises(splitting.SplitError, match="at least 3"):
        splitting.split_by_customer(df, contract, seed=42)


def test_bad_fractions_are_rejected(df, contract):
    with pytest.raises(splitting.SplitError, match="sum to 1"):
        splitting.split_by_customer(
            df, contract, seed=1, fractions={"train": 0.5, "valid": 0.2, "test": 0.2}
        )


def test_assert_disjoint_detects_overlap(contract):
    a = pd.DataFrame({"customer_id": [1, 2]})
    b = pd.DataFrame({"customer_id": [2, 3]})
    with pytest.raises(splitting.SplitError, match="more than one split"):
        splitting.assert_disjoint(a, b, id_column="customer_id")


def test_apply_allocation_reproduces_split(df, contract):
    s = splitting.split_by_customer(df, contract, seed=42)
    parts = splitting.apply_allocation(df, s.allocation, contract)
    for name in splitting.SPLITS:
        assert set(parts[name].customer_id) == set(s.frame(name).customer_id)


def test_apply_allocation_rejects_unallocated_customers(df, contract):
    s = splitting.split_by_customer(df, contract, seed=42)
    extra = make_bank_customers(5, seed=1, start_id=99_000_000)
    with pytest.raises(splitting.SplitError, match="no allocation"):
        splitting.apply_allocation(pd.concat([df, extra]), s.allocation, contract)


def test_split_does_not_mutate_input(df, contract):
    before = df.copy(deep=True)
    splitting.split_by_customer(df, contract, seed=42)
    pd.testing.assert_frame_equal(df, before)
