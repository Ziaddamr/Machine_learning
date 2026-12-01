
from unicodedata import name

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from src.config import SEED

BASELINE_MODELS = {
    "dummy_mean": lambda: DummyRegressor(strategy="mean"),
    "linear_regression": lambda: LinearRegression(),
    "decision_tree": lambda: DecisionTreeRegressor(random_state=SEED),
    "random_forest": lambda: RandomForestRegressor(random_state=SEED),
    "gradient_boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
}


def get_models(name="all") -> dict:

    if name == "all":
        result = {}
        for model_name, make_model in BASELINE_MODELS.items():
            new_model = make_model()
            result[model_name] = new_model

        return result
    if name not in BASELINE_MODELS:
        raise ValueError(
            f"Unknown regression model '{name}'. Available: {list(BASELINE_MODELS)}")
    return {name: BASELINE_MODELS[name]()}


def run_baselines(name="all"):
    from src.evaluation.experiment import run_supervised
    return run_supervised("regression", get_models(name), stage="baseline", plots_for=["linear_regression"])
