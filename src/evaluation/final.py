"""Final model selection, one test-set evaluation, and saving the deployed models."""
import json

import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR, OUTPUTS_DIR, out_dir
from src.evaluation import metrics as M
from src.features.feature_sets import FEATURES, get_X_y_classification, get_X_y_regression
from src.preprocessing.builders import build_pipeline
from src.preprocessing.splits import read_split
from src.regression.models import BASELINE_MODELS as REGRESSION_MODELS
from src.classification.models import BASELINE_MODELS as CLASSIFICATION_MODELS

# Selection rule: best validation score among all baseline and tuned models.
# Models within `tie` of the best count as equal; then the smallest train-validation gap wins.
# Regression: Root Mean Squared Error is the main metric, lower is better; tie = 0.1
# Classification: F1 is the main metric, higher is better; tie = 0.005
RULES = {
    "regression": {"metric": "val_rmse", "lower_is_better": True, "tie": 0.1},
    "classification": {"metric": "val_f1", "lower_is_better": False, "tie": 0.005},
}
def read_results(task):
    tables = []
    for stage in ["baseline", "tuned"]:
        for milestone in ["milestone2", "milestone1"]:
            path = OUTPUTS_DIR / milestone / task / f"{stage}_results.csv"
            if path.exists():
                tables.append(pd.read_csv(path))
                break
    return pd.concat(tables, ignore_index=True)


def choose_model(task):
    rule = RULES[task]
    table = read_results(task)
    table = table[~table["model"].str.startswith("dummy")]   # dummy models are only a reference point
    table = table.sort_values(rule["metric"], ascending=rule["lower_is_better"])
    best_score = table.iloc[0][rule["metric"]]
    close = table[(table[rule["metric"]] - best_score).abs() <= rule["tie"]]
    best = close.sort_values("overfit_gap").iloc[0] 
    return best["model"], best["stage"], best[rule["metric"]]

def build_model(task, model_name, stage):
    models = REGRESSION_MODELS if task == "regression" else CLASSIFICATION_MODELS
    model = models[model_name]()
    if stage == "tuned":
        path = OUTPUTS_DIR / "milestone2" / task / "best_settings.json"
        settings = json.loads(path.read_text(encoding="utf-8"))[model_name]
        model.set_params(**settings)
    return model

def run_final(task):
    rule = RULES[task]
    model_name, stage, val_score = choose_model(task)
    print(f"[{task}] chosen: {model_name} ({stage}), {rule['metric']} = {val_score:.3f}")

    get_X_y = get_X_y_regression if task == "regression" else get_X_y_classification
    train_val = pd.concat([read_split("train"), read_split("validation")], ignore_index=True)
    X_fit, y_fit = get_X_y(train_val)
    X_test, y_test = get_X_y(read_split("test"))

    pipe = build_pipeline(task, build_model(task, model_name, stage))
    pipe.fit(X_fit, y_fit)

    # the ONLY time the test set is scored
    res_dir = out_dir("milestone2", task)
    pred = pipe.predict(X_test)
    if task == "regression":
        test_metrics = M.regression_metrics(y_test, pred)
        M.plot_regression_diagnostics(y_test, pred, f"Final {model_name} - test set",
                                      res_dir / "final_test_diagnostics.png")
    else:
        score = pipe.predict_proba(X_test)[:, 1]
        test_metrics = M.classification_metrics(y_test, pred, score)
        M.plot_confusion(y_test, pred, f"Final {model_name} - test set",
                         res_dir / "final_test_confusion_matrix.png")
        M.plot_roc_pr(y_test, score, f"Final {model_name} - test set",
                      res_dir / "final_test_roc_pr.png")

    numeric, categorical = FEATURES[task]
    results = read_results(task)
    chosen = results[(results["model"] == model_name) & (results["stage"] == stage)].iloc[0]
    info = {
        "task": task, "model": model_name, "stage": stage,
        "selection_rule": f"best {rule['metric']} on validation; models within {rule['tie']} "
                          f"of the best are tied, and the smallest train-validation gap wins",
        "validation_score": float(val_score),
        "overfit_gap": float(chosen["overfit_gap"]),
        "fit_on": "train + validation", "n_fit": len(X_fit), "n_test": len(X_test),
        "test_metrics": test_metrics,
        "numeric_features": numeric, "categorical_features": categorical,
    }
    text = json.dumps(info, indent=2, default=float)
    (res_dir / "final_test_results.json").write_text(text, encoding="utf-8")

    art_dir = ARTIFACTS_DIR / task
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, art_dir / "final_model.joblib")
    (art_dir / "final_model_info.json").write_text(text, encoding="utf-8")
    print(text)
    return info