"""Synthetic bank customers that obey the feature contract.

Used for tests, CI (the real CSV is never in Git). 
The signal is invented: models trained on it say nothing about real
customers. The marginals roughly mimic the real file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_START_ID = 15_000_000


def make_bank_customers(
    n: int = 2000, seed: int = 0, start_id: int = DEFAULT_START_ID
) -> pd.DataFrame:
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = np.random.default_rng(seed)
    country = rng.choice(["France", "Germany", "Spain"], size=n, p=[0.5, 0.25, 0.25])
    gender = rng.choice(["Female", "Male"], size=n, p=[0.45, 0.55])
    age = np.clip(rng.normal(39, 10.5, n), 18, 92).round().astype(int)
    tenure = rng.integers(0, 11, size=n)
    has_balance = rng.random(n) > 0.36
    balance = np.where(has_balance, np.clip(rng.normal(120000, 30000, n), 0, None), 0.0).round(2)
    products = rng.choice([1, 2, 3, 4], size=n, p=[0.51, 0.46, 0.025, 0.005])
    active = rng.binomial(1, 0.5, n)
    card = rng.binomial(1, 0.7, n)
    salary = rng.uniform(11.58, 199992.48, n).round(2)
    score = np.clip(rng.normal(650, 97, n), 350, 850).round().astype(int)

    logit = (
        -1.9
        + 0.06 * (age - 39)
        + 0.8 * (country == "Germany")
        + 0.4 * (gender == "Female")
        - 0.9 * active
        + 1.2 * (products >= 3)
        + 0.3 * (products == 1)
    )
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    if churn.min() == churn.max():  # guarantee both classes for stratified splitting
        churn[: n // 2] = 1 - churn[0]

    return pd.DataFrame(
        {
            "customer_id": np.arange(start_id, start_id + n),
            "credit_score": score,
            "country": country,
            "gender": gender,
            "age": age,
            "tenure": tenure,
            "balance": balance,
            "products_number": products,
            "credit_card": card,
            "active_member": active,
            "estimated_salary": salary,
            "churn": churn,
        }
    )
