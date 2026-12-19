# Data source

| Field | Value |
|---|---|
| Dataset | Bank Customer Churn Prediction (Kaggle "Bank Customer Churn", churn-modelling family) |
| Local file | `data/raw/Bank_Customer_Churn_Prediction.csv` (**not in Git**) |
| SHA-256 | `90f6625c31bdfcb0cde3b94c4f3004e43795e382921d0a5be67c4bd490b38818` |
| Size | 561,600 bytes, 10,000 data rows, 12 columns |
| Licence | **To verify on Kaggle before publishing results** (not checked by the project team yet) |
| Nature | One-row-per-customer snapshot; not an event history; not a randomized retention experiment |

## How to obtain and verify

1. Get the original CSV from the course/team share or Kaggle. Do **not** open and re-save it
   in a spreadsheet application (byte identity is lost).
2. Copy it to `data/raw/Bank_Customer_Churn_Prediction.csv`.
3. Verify: `sha256sum data/raw/Bank_Customer_Churn_Prediction.csv` must print the hash above.
   `bank-churn inspect` and `bank-churn train` also verify it and refuse to run on a mismatch.

A matching hash proves the *bytes* are the ones we recorded. It does not prove the business
data are correct, and it does not let anyone recover the CSV.

## Column roles (actual file)

| Role | Columns |
|---|---|
| Identifier (never an input) | `customer_id` |
| Target (never an input) | `churn` (1 = left the bank = positive class) |
| Numeric inputs | `credit_score`, `age`, `tenure`, `balance`, `products_number`, `estimated_salary` |
| Categorical inputs | `country` (France, Germany, Spain), `gender` (Female, Male) |
| Binary 0/1 inputs | `credit_card`, `active_member` |

## Differences from the project brief

The brief (`Bank_Churn_Operations.docx`) describes the Kaggle `Churn_Modelling.csv` layout from
memory. The supplied file differs:

| Brief | Actual file |
|---|---|
| `Geography` | `country` |
| `NumOfProducts` | `products_number` |
| `HasCrCard` | `credit_card` |
| `IsActiveMember` | `active_member` |
| `Exited` | `churn` |
| `RowNumber`, `Surname` | **absent** |
| `CustomerId` | `customer_id` |

Everyone (B and C included) must use the **actual** names; they are fixed in
`configs/feature_contract.json`.

## Observed facts (from `reports/data_overview.json`)

10,000 rows; 7,963 stayers and 2,037 churners (20.37 %); no null cells; no duplicate
`customer_id`. Re-generate with `uv run bank-churn inspect`.
