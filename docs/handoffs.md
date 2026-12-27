# Handoffs from me

Hand over by **commit + run ID + bundle**, never by "it works on my machine".

## 1. Feature contract

Single source of truth: `configs/feature_contract.json` (version 1.0.0), loaded by
`bank_churn.contract.FeatureContract`. The same JSON is embedded in every `model_info.json`.

| Column | Role | Type | Allowed values / bounds | Null policy |
|---|---|---|---|---|
| `customer_id` | identifier, **never an input** | int | unique | - |
| `churn` | target, **never an input**; positive class = 1 | int | 0 / 1 | - |
| `credit_score` | numeric | float | 300-900 | median imputation |
| `age` | numeric | float | 18-120 | median imputation |
| `tenure` | numeric | float | 0-60 | median imputation |
| `balance` | numeric | float | 0-10,000,000 | median imputation |
| `products_number` | numeric | float | 1-10 | median imputation |
| `estimated_salary` | numeric | float | 0-10,000,000 | median imputation |
| `country` | categorical | string | France, Germany, Spain (known) | own level `__missing__` |
| `gender` | categorical | string | Female, Male (known) | own level `__missing__` |
| `credit_card` | binary | 0/1 | 0 or 1 | most-frequent imputation |
| `active_member` | binary | 0/1 | 0 or 1 | most-frequent imputation |

Rules every consumer can rely on:

- Real column names differ from the project brief (see `references/data_source.md`).
- A missing **column** is a hard failure (`ContractError`); a null **value** is allowed and imputed.
- Blank / whitespace-only strings are nulls; malformed non-blank numbers and out-of-range values fail.
- An **unknown category** is accepted by the model (one-hot all zeros) but this is *not* evidence the
  prediction is reliable: it should count as drift evidence.
- For (API)**: use `known_values` and the bounds to build strict request validation (HTTP 422).
  For tests/drift)**: injected drift must stay inside the bounds, or parsing rejects it.
- Python users can call `FeatureContract.load(path).parse_features(df)`; non-Python users read the JSON.

## 2. Model bundle

Two files, produced by `bank-churn export-bundle` (real, from the registry),
`bank-churn train` (local, version `local`) or `bank-churn stub-bundle` (**synthetic**, `stub: true`):

- `pipeline.joblib`: the complete fitted sklearn Pipeline (preprocessing + classifier). It only needs
  scikit-learn, pandas and joblib to load (tested in a fresh process without this package or MLflow).
- `model_info.json`: `registered_model_name`, `model_version`, `run_id`, `model_uri`, `alias`,
  `model_name`/`model_type`/`model_params`, `feature_columns`, `positive_class`, `threshold`,
  `validation_metrics`, `data_sha256`, `split` (seed, counts, allocation hash), `git`, `environment`,
  `pipeline_sha256`, `stub`, and the embedded `feature_contract`.

`/health` should report `model_version` (and ideally `run_id`) from `model_info.json`.
`load_bundle` verifies `pipeline_sha256` and warns when scikit-learn / pandas / numpy / Python differ
from the training environment. Joblib files are pickles: load only bundles you trust.
Score = `pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]`; label = score >= `threshold`.

**Start now:** `uv run bank-churn stub-bundle` creates `models/stub/` with the final format.

## 3. Metrics format 

We only ask that input statistics use the **contract column names**
and the contract's types (numeric summaries per numeric feature, category counts per categorical
feature, share of nulls and of unknown categories), so drift code can compare to the training reference
without a mapping table. The training reference can be rebuilt from the recorded split
(`bank-churn split` -> `data/processed/split_allocation.csv`, seed 42).

## 4. Drift trigger 

```bash
uv run bank-churn retrain --new-data path/to/recent_labelled.csv --reason drift:age
```

Requirements for `--new-data`: the same columns as the raw CSV (including `churn`), **at least 20 rows**,
unique customer ids that are **fresh** (not in the original train/valid/test). Replayed held-out rows
must be re-labelled with new ids (for example `customer_id + 10_000_000 * week`), otherwise the command
refuses to run so reserved customers cannot enter training.

What it does: trains a fresh candidate (same model as the current version unless `--model` is given) on the
original training split plus ~70 % of the new rows, scores **both** the candidate and the current model on the
same validation customers (original validation + ~30 % of the new rows), logs an MLflow run, registers the
**next numbered version**, and moves only the `candidate` alias. It never promotes.

Output for the gate: `reports/retrain_report.json` (`current`/`candidate` metrics, `primary_metric_delta`,
`candidate_beats_current_on_validation`, run IDs, versions, data hashes). The delta is informational: the
decision is B's.

## 5. Promotion decision 

Aliases (`churn-bank`): `candidate` = newest version awaiting a decision, `champion` = version in production.
After a "go": `uv run bank-churn set-alias --alias champion --version N`, then
`uv run bank-churn export-bundle --alias champion --out models/bundle` gives the bundle for the v2 image.
Until `champion` exists, "the current model" means the `candidate` alias at the time of retraining.

Honest limit: the simulated drift data derive from held-out rows, so after a retrain the original test split
is no longer an independent measure of the new model. Use the combined validation set for the gate and say so
in the report.
