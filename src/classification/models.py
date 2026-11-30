from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.config import SEED

BASELINE_MODELS = {
    "dummy_most_frequent": lambda: DummyClassifier(strategy="most_frequent"),
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
}


def get_models(name="all") -> dict:

    result = {}
    if name == "all":
        for model_name, make_model in BASELINE_MODELS.items():
            new_model = make_model()
            result[model_name] = new_model
    elif name in BASELINE_MODELS:
        result[name] = BASELINE_MODELS[name]()

    if len(result) == 0:
        raise ValueError(
            f"Unknown classification model '{name}'. Available: {list(BASELINE_MODELS)}")

    return result


def run_baselines(name="all"):
    from src.evaluation.experiment import run_supervised
    return run_supervised("classification", get_models(name), stage="baseline",
                          plots_for=["logistic_regression"])
