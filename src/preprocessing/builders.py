import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CONFIG
from src.features.engineering import prepare
from src.features.feature_sets import FEATURES

LOG_COLUMNS = CONFIG["preprocessing"]["log_transform"]
MIN_FREQ = CONFIG["preprocessing"]["onehot_min_frequency"]


def build_preprocessor(numeric, categorical, scale=True, log_cols=None) -> ColumnTransformer:

    log_cols = [c for c in (
        LOG_COLUMNS if log_cols is None else log_cols) if c in numeric]
    plain_cols = [c for c in numeric if c not in log_cols]

    def num_pipe(log):
        steps = [("impute", SimpleImputer(strategy="median"))]
        if log:
            steps.append(("log1p", FunctionTransformer(
                np.log1p, feature_names_out="one-to-one")))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_FREQ, sparse_output=False)),
    ])

    transformers = []
    if log_cols:
        transformers.append(("num_log", num_pipe(True), log_cols))
    if plain_cols:
        transformers.append(("num", num_pipe(False), plain_cols))
    if categorical:
        transformers.append(("cat", cat_pipe, categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_pipeline(task: str, estimator, scale=True, reducer=None) -> Pipeline:
    numeric, categorical = FEATURES[task]

    steps = [
        ("prepare", FunctionTransformer(prepare)),
        ("preprocess", build_preprocessor(numeric, categorical, scale=scale)),
    ]

    if reducer is not None:
        steps.append(("reduce", reducer))

    steps.append(("model", estimator))
    return Pipeline(steps)
