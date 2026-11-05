"""One experimental protocol for every supervised model, so comparisons are fair:

  * same cleaned split (train / validation), same feature set per task
  * pipeline = prepare -> preprocess -> model, fitted on TRAIN only
  * 5-fold CV on TRAIN (preprocessing re-fitted inside each fold)
  * one score on VALIDATION
  * the TEST split is never loaded here
Each run records preprocessing config, feature representation, hyperparameters,
CV + validation results and training time (spec section 12).
"""
import json
import time

import joblib
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from src.config import ARTIFACTS_DIR, CONFIG, SEED, out_dir
from src.evaluation import metrics as M
from src.features import feature_sets as F
from src.preprocessing.builders import build_pipeline
from src.preprocessing.splits import read_split

TASKS = {
    "regression": {"xy": F.get_X_y_regression, "cv": KFold, "scoring": M.REGRESSION_CV_SCORING},
    "classification": {"xy": F.get_X_y_classification, "cv": StratifiedKFold,
                       "scoring": M.CLASSIFICATION_CV_SCORING},
}


def _json_safe(params: dict) -> dict:
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in params.items()}


def run_supervised(task: str, models: dict, stage: str = "baseline", plots_for=None) -> pd.DataFrame:
    """models: {name: unfitted estimator}. Returns a results table (one row per model)."""
    spec = TASKS[task]
    train, val = read_split("train"), read_split("validation")
    X_tr, y_tr = spec["xy"](train)
    X_va, y_va = spec["xy"](val)

    res_dir = out_dir("milestone1", task)
    art_dir = ARTIFACTS_DIR / task
    art_dir.mkdir(parents=True, exist_ok=True)
    cv = spec["cv"](n_splits=CONFIG["cv"]["n_folds"], shuffle=True, random_state=SEED)
    numeric, categorical = F.FEATURES[task]

    rows = []
    for name, estimator in models.items():
        print(f"[{task}] {name}: 5-fold CV on train ...", flush=True)
        pipe = build_pipeline(task, estimator)
        cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=spec["scoring"], n_jobs=-1)

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - t0

        if task == "regression":
            pred = pipe.predict(X_va)
            val_metrics = M.regression_metrics(y_va, pred)
        else:
            pred = pipe.predict(X_va)
            score = pipe.predict_proba(X_va)[:, 1]
            val_metrics = M.classification_metrics(y_va, pred, score)

        n_features = len(pipe.named_steps["preprocess"].get_feature_names_out())
        row = {"task": task, "model": name, "stage": stage, "n_train": len(X_tr), "n_validation": len(X_va),
               "n_features_after_preprocessing": n_features, "fit_seconds": round(fit_seconds, 3),
               **M.summarise_cv(cv_res, spec["scoring"]),
               **{f"val_{k}": v for k, v in val_metrics.items()}}
        rows.append(row)

        record = {**row, "hyperparameters": _json_safe(estimator.get_params()),
                  "numeric_features": numeric, "categorical_features": categorical,
                  "preprocessing": {"numeric": "median impute -> log1p (skewed) -> StandardScaler",
                                    "log1p_columns": [c for c in CONFIG["preprocessing"]["log_transform"]
                                                      if c in numeric],
                                    "categorical": "mode impute -> one-hot",
                                    "onehot_min_frequency": CONFIG["preprocessing"]["onehot_min_frequency"]},
                  "cv": f"{type(cv).__name__}(n_splits={cv.n_splits}, shuffle=True, random_state={SEED})",
                  "seed": SEED}
        (res_dir / f"{name}_run.json").write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
        joblib.dump(pipe, art_dir / f"{name}_{stage}.joblib")

        if plots_for is None or name in plots_for:
            if task == "regression":
                M.plot_regression_diagnostics(y_va, pred, f"{name} ({stage}) - ADR", res_dir / f"{name}_diagnostics.png")
            else:
                M.plot_confusion(y_va, pred, f"{name} ({stage}) - validation", res_dir / f"{name}_confusion_matrix.png")
                M.plot_roc_pr(y_va, score, f"{name} ({stage}) - IsCanceled", res_dir / f"{name}_roc_pr.png")

    table = pd.DataFrame(rows)
    table.to_csv(res_dir / f"{stage}_results.csv", index=False)
    return table
