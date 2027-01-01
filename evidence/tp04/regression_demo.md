# TP04 Deliberate-Regression Demo

## How to deliberately break the Pipeline

Temporarily change `handle_unknown="ignore"` to `handle_unknown="error"` in
`src/bank_churn/pipeline.py` (within the function `build_preprocessor()`).

## Red run (make sure the test catches the regression)

Command:
`uv run pytest tests/test_model_behaviour.py -v`

Output:

```text
bank-churn) bernard@MacBook-Air-3 Bank_Churn_MLOps % uv run pytest tests/test_model_behaviour.py -v
============================================================================== test session starts ===============================================================================
platform darwin -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0 -- /Users/bernard/projects/team_projects/Bank_Churn_MLOps/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/bernard/projects/team_projects/Bank_Churn_MLOps
configfile: pyproject.toml
plugins: cov-7.1.0, anyio-4.16.0
collected 6 items

tests/test_model_behaviour.py::test_missing_feature_raises_contract_error PASSED                                                                                           [ 16%]
tests/test_model_behaviour.py::test_unknown_category_is_accepted_with_valid_probabilities FAILED                                                                           [ 33%]
tests/test_model_behaviour.py::test_probability_contract PASSED                                                                                                            [ 50%]
tests/test_model_behaviour.py::test_save_and_reload_matches_within_tolerance PASSED                                                                                        [ 66%]
tests/test_model_behaviour.py::test_split_has_no_customer_overlap_and_test_is_reserved PASSED                                                                              [ 83%]
tests/test_model_behaviour.py::test_preprocessing_fits_on_training_data_only PASSED                                                                                        [100%]

==================================================================================== FAILURES ====================================================================================
___________________________________________________________ test_unknown_category_is_accepted_with_valid_probabilities ___________________________________________________________

stub_bundle = Bundle(pipeline=Pipeline(steps=[('preprocessor',
                 ColumnTransformer(transformers=[('num',
            ...15502801, 'f1': 0.125, 'precision': 0.2222222222222222, 'recall': 0.08695652173913043, 'roc_auc': 0.6239354549529359}})
sample_customers =     customer_id  credit_score  country  gender  age  tenure    balance  products_number  credit_card  active_member  e...     776   France    Male   49       5  148843.12                1            1              1          69101.09      0

    def test_unknown_category_is_accepted_with_valid_probabilities(stub_bundle, sample_customers):
        unseen_df = sample_customers.copy()
        unseen_df.loc[unseen_df.index[:5], "country"] = "Brazil"
        unseen_df.loc[unseen_df.index[5:8], "gender"] = "Other"

>       scores = prediction.predict_scores(stub_bundle, unseen_df)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_model_behaviour.py:36:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
src/bank_churn/prediction.py:15: in predict_scores
    return positive_scores(bundle.pipeline, X, bundle.info["positive_class"])
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
src/bank_churn/evaluation.py:33: in positive_scores
    return pipeline.predict_proba(X)[:, idx]
           ^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/pipeline.py:1030: in predict_proba
    Xt = transform.transform(Xt)
         ^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/utils/_set_output.py:321: in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/compose/_column_transformer.py:1070: in transform
    Xs = self._call_func_on_transformers(
.venv/lib/python3.12/site-packages/sklearn/compose/_column_transformer.py:883: in _call_func_on_transformers
    return Parallel(n_jobs=self.n_jobs)(jobs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/utils/parallel.py:93: in __call__
    return super().__call__(iterable_with_config_and_warning_filters)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/joblib/parallel.py:2012: in __call__
    return output if self.return_generator else list(output)
                                                ^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/joblib/parallel.py:1940: in _get_sequential_output
    res = func(*args, **kwargs)
          ^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/utils/parallel.py:186: in __call__
    return self.function(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/pipeline.py:1657: in _transform_one
    res = transformer.transform(X, **params["transform"])
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/pipeline.py:1213: in transform
    Xt = transform.transform(Xt, **routed_params[name].transform)
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/utils/_set_output.py:321: in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
.venv/lib/python3.12/site-packages/sklearn/preprocessing/_encoders.py:1042: in transform
    X_int, X_mask = self._transform(
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

self = OneHotEncoder(sparse_output=False)
X = array([['Brazil', 'Male'],
       ['Brazil', 'Male'],
       ['Brazil', 'Male'],
       ['Brazil', 'Male'],
       ['B...  ['Germany', 'Female'],
       ['France', 'Male'],
       ['Spain', 'Male'],
       ['France', 'Male']], dtype=object)
handle_unknown = 'error', ensure_all_finite = 'allow-nan', warn_on_unknown = False, ignore_category_indices = None

    def _transform(
        self,
        X,
        handle_unknown="error",
        ensure_all_finite=True,
        warn_on_unknown=False,
        ignore_category_indices=None,
    ):
        X_list, n_samples, n_features = self._check_X(
            X, ensure_all_finite=ensure_all_finite
        )
        validate_data(self, X=X, reset=False, skip_check_array=True)

        X_int = np.zeros((n_samples, n_features), dtype=int, order="F")
        X_mask = np.ones((n_samples, n_features), dtype=bool, order="F")

        columns_with_unknown = []
        for i in range(n_features):
            Xi = X_list[i]
            X_int[:, i] = _encode(Xi, uniques=self.categories_[i])
            X_mask[:, i] = X_int[:, i] != -1

            if not np.all(X_mask[:, i]):
                if handle_unknown == "error":
                    diff = _unique(Xi[~X_mask[:, i]])
                    msg = (
                        "Found unknown categories {0} in column {1}"
                        " during transform".format(diff, i)
                    )
>                   raise ValueError(msg)
E                   ValueError: Found unknown categories ['Brazil'] in column 0 during transform

.venv/lib/python3.12/site-packages/sklearn/preprocessing/_encoders.py:223: ValueError
============================================================================ short test summary info =============================================================================
FAILED tests/test_model_behaviour.py::test_unknown_category_is_accepted_with_valid_probabilities - ValueError: Found unknown categories ['Brazil'] in column 0 during transform
========================================================================== 1 failed, 5 passed in 2.33s ===========================================================================
```

## Fix and green run

Revert the `handle_unknown="error"` back to `handle_unknown="ignore"`.

Command:
`uv run pytest tests/test_model_behaviour.py -v`

Output:

```text
(bank-churn) bernard@MacBook-Air-3 Bank_Churn_MLOps % uv run pytest tests/test_model_behaviour.py -v
============================================================================== test session starts ===============================================================================
platform darwin -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0 -- /Users/bernard/projects/team_projects/Bank_Churn_MLOps/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/bernard/projects/team_projects/Bank_Churn_MLOps
configfile: pyproject.toml
plugins: cov-7.1.0, anyio-4.16.0
collected 6 items

tests/test_model_behaviour.py::test_missing_feature_raises_contract_error PASSED                                                                                           [ 16%]
tests/test_model_behaviour.py::test_unknown_category_is_accepted_with_valid_probabilities PASSED                                                                           [ 33%]
tests/test_model_behaviour.py::test_probability_contract PASSED                                                                                                            [ 50%]
tests/test_model_behaviour.py::test_save_and_reload_matches_within_tolerance PASSED                                                                                        [ 66%]
tests/test_model_behaviour.py::test_split_has_no_customer_overlap_and_test_is_reserved PASSED                                                                              [ 83%]
tests/test_model_behaviour.py::test_preprocessing_fits_on_training_data_only PASSED                                                                                        [100%]

=============================================================================== 6 passed in 2.01s ================================================================================
```
