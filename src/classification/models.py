
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.config import SEED

BASELINE_MODELS = {
    "dummy_most_frequent": lambda: DummyClassifier(strategy="most_frequent"),
    # default hyper-parameters (C=1.0, L2); max_iter raised only so the solver converges
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
}


def get_models(name="all") -> dict:
    if name == "all":
        return {k: f() for k, f in BASELINE_MODELS.items()}
    if name not in BASELINE_MODELS:
        raise ValueError(
            f"Unknown classification model '{name}'. Available: {list(BASELINE_MODELS)}")
    return {name: BASELINE_MODELS[name]()}


def run_baselines(name="all"):
    from src.evaluation.experiment import run_supervised
    return run_supervised("classification", get_models(name), stage="baseline",
                          plots_for=["logistic_regression"])
