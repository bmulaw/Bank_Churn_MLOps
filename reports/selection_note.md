# Model selection note

*Generated 2026-12-23T19:17:10+00:00 from commit `600f0142db` (uncommitted changes present).*

## Criterion chosen in advance

- Primary metric: **validation average_precision** (from positive-class scores).
- Rationale (written in `configs/train.json` before training): Chosen BEFORE any model was trained. Churn is ~20 % of customers, so accuracy is misleading (always 'stay' scores ~80 %). Average precision summarises precision/recall over all thresholds from continuous positive-class scores, so it does not depend on the 0.5 cut-off.
- Supporting metrics at threshold 0.5: precision, recall, F1, accuracy.
- Rule: Pick the learned model with the highest validation primary metric. Any model within tie_tolerance of the best is a tie; among ties pick the simplest per simplicity_order. The majority-class baseline is reported but never selected.
- The test split was **not** used. Selection is based on validation only.

## Candidates (same split, same features, same metric definitions)

| Model | AP | Precision | Recall | F1 | Accuracy | Fit s | Selected |
|---|---:|---:|---:|---:|---:|---:|:---:|
| dummy_baseline | 0.2040 | 0.0000 | 0.0000 | 0.0000 | 0.7960 | 0.01 |  |
| logistic_regression | 0.4992 | 0.6207 | 0.2206 | 0.3255 | 0.8135 | 0.03 |  |
| random_forest | 0.7090 | 0.7912 | 0.4828 | 0.5997 | 0.8685 | 1.09 |  |
| hist_gradient_boosting | 0.7211 | 0.7545 | 0.5123 | 0.6102 | 0.8665 | 0.16 | yes |

## Decision

'hist_gradient_boosting' has the highest validation average_precision (0.7211).

Models inside the tie tolerance: hist_gradient_boosting.

## Caveats

- One split, one seed: differences smaller than split-to-split noise are not evidence of a better algorithm.
- Threshold 0.5 on uncalibrated probabilities; recall at 0.5 depends on the class imbalance and is not a business-optimised operating point.
- Fit durations are descriptive on this machine, not a deployment benchmark.

## Provenance

- Raw data SHA-256: `90f6625c31bdfcb0cde3b94c4f3004e43795e382921d0a5be67c4bd490b38818`
- Split seed 42, counts {'train': 6000, 'valid': 2000, 'test': 2000}, allocation SHA-256 `32fbcd211de3b60d33f11400a563f7a9f8d5a7d8574152ebdafa72fe675a4726`
- Feature contract version 1.0.0
