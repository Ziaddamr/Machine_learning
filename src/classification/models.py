from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED

BASELINE_MODELS = {
    "dummy_most_frequent": lambda: DummyClassifier(strategy="most_frequent"),
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=SEED),
    "random_forest": lambda: RandomForestClassifier(random_state=SEED),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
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
                          plots_for=None)
