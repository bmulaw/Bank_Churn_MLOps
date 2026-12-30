# Bank churn: data, training and model registry

## Group 2: Samruddhi KELKAR, Birhanemeskel (Bernard) MULAW, Shreya NAGENDRA PRASAD

Predict how likely a bank customer is to leave (`churn = 1`). The point is the reproducible system around
the model: pinned environment, immutable data with a recorded hash, one config-driven sklearn Pipeline,
tracked runs, a registered model version, a retrain command, and bundles other people can build on.
Covers **TP01, TP02, TP03** and the **retrain** command; Bernard (tests/CI/drift/gate) and Shreya (API/Docker/K8s) build on it.

## Layout

| Path | Purpose |
|---|---|
| `src/bank_churn/` | package: `contract`, `dataset`, `inspection`, `splitting`, `pipeline`, `evaluation`, `training`, `bundle`, `prediction`, `tracking`, `registry`, `retrain`, `stub`, `cli` |
| `configs/feature_contract.json`, `configs/train.json` | feature contract; split, metric, selection rule, models, MLflow names |
| `data/raw/` | the original CSV (**not in Git**; see `references/data_source.md`) |
| `reports/` | small tracked evidence: inspection, comparison, selection note, TP03 summary |
| `evidence/tp01/` | environment recreation before/after |
| `models/`, `mlflow.db`, `mlartifacts/` | generated; kept on disk, ignored by Git |
| `docs/handoffs.md` | interfaces for others|
| `tests/` | pytest suite (synthetic data; the real-CSV tests skip if the file is absent) |

## Setup

```bash
uv sync --locked                     # exact environment from uv.lock (Python 3.11-3.12)
cp /path/to/Bank_Customer_Churn_Prediction.csv data/raw/
sha256sum data/raw/Bank_Customer_Churn_Prediction.csv   # must equal references/data_source.md
uv run pytest                        # tests
```

## Commands (run from the project root)

| Step | Command |
|---|---|
| Inspect data (TP01) | `uv run bank-churn inspect` -> `reports/data_overview.json` |
| Split allocation | `uv run bank-churn split` -> `data/processed/split_allocation.csv` |
| Compare models locally (TP02) | `uv run bank-churn train` -> `reports/model_comparison.{json,csv}`, `reports/selection_note.md`, `models/local/` |
| Start MLflow (terminal 1) | `uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts` |
| Tracked training + register (TP03) | `uv run bank-churn train --register` -> one run per candidate, `churn-bank` version, alias `candidate`, `reports/registration_record.json` |
| Fresh-process check | `uv run bank-churn verify-model` (exit 0 only if predictions match within 1e-6) |
| Bundle for next team member | `uv run bank-churn export-bundle` -> `models/bundle/{pipeline.joblib,model_info.json}` |
| Stub bundle (synthetic) | `uv run bank-churn stub-bundle` |
| Retrain (drift trigger) | `uv run bank-churn retrain --new-data new.csv --reason drift:age` |
| Move an alias | `uv run bank-churn set-alias --alias champion --version 2` |

If port 5000 is busy, use 5001 in the server command, in `configs/train.json` and with `--tracking-uri`.
`make` targets wrap the same commands (see `Makefile`).

## Design decisions

- **Task:** `churn = 1` is the positive class. `customer_id` and `churn` are never features.
- **Features (10):** 6 numeric, `country`, `gender`, and the 0/1 flags `credit_card`, `active_member`.
  The flags are a *binary* group: imputed (most frequent), not scaled, not one-hot encoded, so each stays one
  interpretable column.
- **Preprocessing (learned from training data only):** median impute + standard scale for numeric; constant
  `__missing__` + one-hot (`handle_unknown="ignore"`) for categorical. Stateless parsing (blank -> null,
  bounds, types) lives in the contract and is applied identically at inference.
- **Split:** by customer id, stratified, 60/20/20, seed 42. The test split is reserved: code refuses to read it
  during selection.
- **Metric chosen before results:** validation average precision (accuracy is misleading at ~20 % churn);
  precision/recall/F1 at threshold 0.5 reported alongside. Close scores (within 0.005) prefer the simpler model.
  The rule is committed in `configs/train.json` before any training.
- **Models:** majority-class baseline, logistic regression, random forest, HistGradientBoosting.

## Results (one split, one seed, validation only)

| Model | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| baseline (most frequent) | 0.204 | 0.000 | 0.000 | 0.000 |
| logistic regression | 0.499 | 0.621 | 0.221 | 0.326 |
| random forest | 0.709 | 0.791 | 0.483 | 0.600 |
| **HistGradientBoosting (selected)** | **0.721** | 0.755 | 0.512 | 0.610 |

The 0.012 gap between the Histogram-Based Gradient Boosting and the Random Forest is above the tie tolerance, but this is one split: do not read it as significant.
The logistic model is weak because churn depends non-linearly on features such as age and number of products.
Details: `reports/selection_note.md`. Regenerate on your machine with `uv run bank-churn train`.

## Where tracking data lives, and how to recover the model

- `mlflow.db` (SQLite backend): experiments, runs, params, metrics, tags, registry versions and aliases.
- `mlartifacts/`: logged model files, confusion matrices, provenance JSON.
- Restart the server from the same project root with the same command and everything is still there.
- Recover the selected model in a new process: `models:/churn-bank@candidate` (or a specific version), or
  `uv run bank-churn export-bundle` for the two-file bundle.
- Database without artifacts: runs and versions are listed but models cannot be loaded. Artifacts without the
  database: files exist but nothing says which run, version or alias they belong to.
- A colleague on another machine also needs the same tracking server (or exported artifacts) **and** a compatible
  environment (`uv.lock`) **and** the original CSV (verified by SHA-256). A run ID alone is not enough.

## Limits

- Synthetic stub and any replayed "drift" data say nothing about real customers.
- One split and one seed; no cross-validation; thresholds not tuned to a business cost.
- Probabilities are not calibrated. Unknown categories are tolerated, not trusted.
- A matching hash proves identical bytes, not correct data; the Kaggle licence still has to be checked.
- Local MLflow only: sharing needs a team server or exported artifacts.
