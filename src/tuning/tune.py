import json

from sklearn.model_selection import RandomizedSearchCV

from src.config import SEED, out_dir
from src.evaluation.experiment import run_supervised
from src.features.feature_sets import get_X_y_classification, get_X_y_regression
from src.preprocessing.builders import build_pipeline
from src.preprocessing.splits import read_split
from src.regression.models import BASELINE_MODELS as REGRESSION_MODELS
from src.classification.models import BASELINE_MODELS as CLASSIFICATION_MODELS
from src.tuning.search_spaces import REGRESSION, CLASSIFICATION


def tune(task, model_name):
    if task == "regression":
        train_data = read_split("train")
        X_train, y_train = get_X_y_regression(train_data)

        pipeline = build_pipeline(
            "regression", REGRESSION_MODELS[model_name]())
        knobs = {"model__" + knob: values for knob,
                 values in REGRESSION[model_name].items()}

        search = RandomizedSearchCV(pipeline, knobs, n_iter=10, cv=3,
                                    scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1, verbose=1)
        search.fit(X_train, y_train)

        best_settings = search.best_params_
        best_rmse = -search.best_score_
        print(f"{model_name}: best RMSE = {best_rmse:.2f}")
        print(best_settings)
        return best_settings

    elif task == "classification":
        train_data = read_split("train")
        X_train, y_train = get_X_y_classification(train_data)

        pipeline = build_pipeline(
            "classification", CLASSIFICATION_MODELS[model_name]())
        knobs = {"model__" + knob: values for knob,
                 values in CLASSIFICATION[model_name].items()}

        search = RandomizedSearchCV(pipeline, knobs, n_iter=10, cv=3,
                                    scoring="f1", random_state=SEED, n_jobs=-1, verbose=1)
        search.fit(X_train, y_train)

        best_settings = search.best_params_
        best_f1 = search.best_score_
        print(f"{model_name}: best F1 = {best_f1:.3f}")
        print(best_settings)
        return best_settings


def tune_all(task):
    all_best_settings = {}
    if task == "regression":
        for model_name in REGRESSION:
            all_best_settings[model_name] = tune(task, model_name)
    elif task == "classification":
        for model_name in CLASSIFICATION:
            all_best_settings[model_name] = tune(task, model_name)
    return all_best_settings


def remove_prefix(settings):
    clean = {}
    for knob, value in settings.items():
        clean_name = knob.replace("model__", "")
        clean[clean_name] = value
    return clean


def build_tuned_models(task, all_best_settings):
    if task == "regression":
        models = REGRESSION_MODELS
    else:
        models = CLASSIFICATION_MODELS

    basket = {}
    for model_name, settings in all_best_settings.items():
        clean_settings = remove_prefix(settings)
        model = models[model_name]()
        model.set_params(**clean_settings)
        basket[model_name] = model
    return basket


def save_best_settings(task, all_best_settings):
    clean = {}
    for model_name, settings in all_best_settings.items():
        clean[model_name] = remove_prefix(settings)

    path = out_dir("milestone2", task) / "best_settings.json"
    path.write_text(json.dumps(clean, indent=2, default=str), encoding="utf-8")
    print(f"Best settings saved to {path}")


def run_tuning(task):
    all_best_settings = tune_all(task)
    basket = build_tuned_models(
        task, all_best_settings)
    # save for the report
    save_best_settings(task, all_best_settings)
    # score like the baseline
    return run_supervised(task, basket, stage="tuned", plots_for=None)
