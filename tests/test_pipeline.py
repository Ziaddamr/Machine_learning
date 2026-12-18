"""Sanity and leakage tests.  Run from the project root:  python -m pytest -q

They check the things that would silently ruin results if they broke:
data loading, cleaning rules, the split, the feature lists (leakage) and the pipeline.
"""
import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.data.load import EXPECTED_COLUMNS, load_raw
from src.evaluation import experiment
from src.features import feature_sets as F
from src.features.engineering import prepare
from src.preprocessing.builders import build_pipeline
from src.preprocessing.cleaning import clean, drop_invalid_rows


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def cleaned(raw):
    return drop_invalid_rows(raw)


# ---------------------------------------------------------------- data loading
def test_raw_file_is_h2(raw):
    assert raw.shape == (79330, 31)
    assert list(raw.columns) == EXPECTED_COLUMNS


def test_text_padding_is_stripped(raw):
    assert not raw["Meal"].str.contains(" ").any()


# ---------------------------------------------------------------- cleaning
def test_clean_handles_missing_values():
    df = pd.DataFrame({"Agent": ["NULL", "9"], "Company": ["NULL", "40"],
                       "Country": [np.nan, "PRT"], "Children": [np.nan, 2]})
    out = clean(df)
    assert out["Agent"].tolist() == ["MISSING", "9"]
    assert out["Company"].tolist() == ["MISSING", "40"]
    assert out["Country"].tolist() == ["UNKNOWN", "PRT"]
    assert out["Children"].tolist() == [0, 2]


def test_invalid_rows_and_duplicates_removed(cleaned):
    guests = cleaned["Adults"] + \
        cleaned["Children"].fillna(0) + cleaned["Babies"]
    nights = cleaned["StaysInWeekendNights"] + cleaned["StaysInWeekNights"]
    assert (guests > 0).all()
    assert (nights > 0).all()
    assert cleaned["ADR"].between(0, 5000, inclusive="left").all()
    assert not cleaned.duplicated().any()


# ---------------------------------------------------------------- feature engineering
def test_engineered_features():
    row = pd.DataFrame({"StaysInWeekendNights": [2], "StaysInWeekNights": [3], "Adults": [2],
                        "Children": [1], "Babies": [0], "ArrivalDateMonth": ["August"]})
    out = prepare(row)
    assert out.loc[0, "TotalNights"] == 5
    assert out.loc[0, "TotalGuests"] == 3
    assert out.loc[0, "ArrivalMonthNum"] == 8


# ---------------------------------------------------------------- leakage
@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_no_leaky_columns_in_features(task):
    numeric, categorical = F.FEATURES[task]
    assert not set(numeric + categorical) & set(F.LEAKY_COLUMNS)


def test_targets_are_not_inputs():
    assert "ADR" not in F.REGRESSION_INPUTS
    assert "IsCanceled" not in F.REGRESSION_INPUTS
    assert "IsCanceled" not in F.CLASSIFICATION_INPUTS
    assert "IsCanceled" not in F.CLUSTERING_INPUTS


def test_test_split_is_never_used_in_experiments():
    """The final test set must stay untouched until final evaluation."""
    assert 'read_split("test")' not in inspect.getsource(experiment)


def test_split_has_no_overlap():
    from src.data.split import make_split
    from src.preprocessing.splits import read_split
    make_split()
    parts = {n: read_split(n) for n in ("train", "validation", "test")}
    keys = {n: set(map(tuple, p.astype(str).values)) for n, p in parts.items()}
    assert not keys["train"] & keys["test"]
    assert not keys["train"] & keys["validation"]
    assert not keys["validation"] & keys["test"]
    rates = [p["IsCanceled"].mean() for p in parts.values()]
    # stratified split keeps the cancel rate
    assert max(rates) - min(rates) < 0.01


# ---------------------------------------------------------------- pipeline
def test_pipelines_fit_and_predict(cleaned):
    sample = cleaned.sample(2000, random_state=42)
    X, y = F.get_X_y_regression(sample)
    reg = build_pipeline("regression", LinearRegression()).fit(X, y)
    assert reg.predict(X).shape == (len(X),)

    X, y = F.get_X_y_classification(sample)
    clf = build_pipeline(
        "classification", LogisticRegression(max_iter=2000)).fit(X, y)
    proba = clf.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_pipeline_handles_unseen_category_and_missing_value(cleaned):
    sample = cleaned.sample(2000, random_state=42)
    X, y = F.get_X_y_regression(sample)
    pipe = build_pipeline("regression", LinearRegression()).fit(X, y)
    new = X.iloc[[0]].copy()
    new["Country"] = "XYZ"        # never seen in training
    new["LeadTime"] = np.nan      # user left it empty
    assert np.isfinite(pipe.predict(new)).all()


# ---------------------------------------------------------------- clustering
def test_gmm_is_not_degenerate(cleaned):
    """reg_covar must stop components shrinking onto 0/1 columns (positive log-likelihood = collapse)."""
    from src.clustering.gmm import CFG, build_gmm_pipeline
    assert CFG["reg_covar"] >= 1e-3
    X = F.get_X_clustering(cleaned.sample(3000, random_state=42))
    pipe = build_gmm_pipeline(3, "full")
    pipe.set_params(model__n_init=1)
    pipe.fit(X)
    assert pipe[-1].score(pipe[:-1].transform(X)) < 0