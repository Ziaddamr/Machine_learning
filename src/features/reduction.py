import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


from src.config import SEED, out_dir
from src.evaluation import metrics as M
from src.evaluation.experiment import TASKS, run_supervised
from src.evaluation.plotting import BLUE, ORANGE, plt, save
from src.preprocessing.builders import build_pipeline
from src.preprocessing.splits import read_split
from src.tuning.tune import build_tuned_models

VARIANCE_TO_KEEP = 0.95

MODELS_TO_COMPARE = {
    "regression": ["decision_tree", "gradient_boosting"],
    "classification": ["logistic_regression", "gradient_boosting"],
}

OUT = ("milestone2", "reduction")

# component counts tried in the validation curve; "all" = PCA rotation only, nothing dropped
N_COMPONENTS_TO_TRY = [5, 10, 20, 34, 50, "all"]


def explained_variance(task):
    """Fit PCA on the TRAIN split only, plot cumulative explained variance, return the chosen n."""
    X_tr, _ = TASKS[task]["xy"](read_split("train"))
    Z = build_pipeline(task, "passthrough").fit_transform(X_tr)

    pca = PCA(random_state=SEED).fit(Z)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n = int(np.argmax(cumulative >= VARIANCE_TO_KEEP) + 1)

    table = pd.DataFrame({
        "component": np.arange(1, len(cumulative) + 1),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative": cumulative,
    })
    table.to_csv(out_dir(*OUT) /
                 f"{task}_pca_explained_variance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["component"], table["cumulative"], color=BLUE)
    ax.axhline(VARIANCE_TO_KEEP, color=ORANGE, linestyle="--", linewidth=1)
    ax.axvline(n, color=ORANGE, linestyle="--", linewidth=1)
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title(f"PCA on {task} features: {n} of {Z.shape[1]} components keep "
                 f"{VARIANCE_TO_KEEP:.0%} of the variance")
    save(fig, out_dir(*OUT) / f"{task}_pca_explained_variance.png")

    print(f"[{task}] PCA: {Z.shape[1]} features -> {n} components keep {cumulative[n - 1]:.1%} of the variance")
    return n


def plot_lda_projection():
    """Fit LDA on TRAIN, project VALIDATION onto its single direction, histogram by class."""
    X_tr, y_tr = TASKS["classification"]["xy"](read_split("train"))
    X_va, y_va = TASKS["classification"]["xy"](read_split("validation"))
    """Hena benesta5dem el training x w y 3alashan netala3 bihom el weights
       el hanesta5demha ma3 el x validation
       El fekra hena we7na ben transform benesta5dem el X validation bas
       w bentala3 el z w ba3d keda ben plot el z di w 
       ben7ot el lon beta3 el histogram 3ala asas el y validation 
       fa 3alashan ne7aded ba3d keda  bene7tag ne7ot threshold masalan if z > .. da keda kaza
       """
    pipe = build_pipeline("classification", "passthrough",
                          reducer=LinearDiscriminantAnalysis(n_components=1))
    pipe.fit(X_tr, y_tr)
    z = pipe.transform(X_va)[:, 0]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(z.min(), z.max(), 60)
    ax.hist(z[y_va.to_numpy() == 0], bins=bins, alpha=0.6,
            color=BLUE, label="Not canceled (0)")
    ax.hist(z[y_va.to_numpy() == 1], bins=bins,
            alpha=0.6, color=ORANGE, label="Canceled (1)")
    ax.set_xlabel("LDA component 1")
    ax.set_ylabel("Validation bookings")
    ax.set_title("Validation bookings projected onto the single LDA direction")
    ax.legend()
    save(fig, out_dir(*OUT) / "classification_lda_projection.png")


def tuned_models(task):
    """Fresh copies of the compared models, with their tuned settings from best_settings.json."""
    """Bengib el best settings 3alashan neshof el pca fe3lan
       hay help naf el model el e7na han runno wala la"""
    path = out_dir("milestone2", task) / "best_settings.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python main.py tune --task {task}` first.")
    settings = json.loads(path.read_text(encoding="utf-8"))
    chosen = {name: settings[name] for name in MODELS_TO_COMPARE[task]}
    return build_tuned_models(task, chosen)


def components_curve(task, chosen_n):
    """Back the 95%-variance rule with performance: fit each compared tuned model on TRAIN with
    several PCA sizes and score it on VALIDATION (never test). Also scores the original features
    (no PCA) as a reference line. Saves a CSV and a plot."""
    X_tr, y_tr = TASKS[task]["xy"](read_split("train"))
    X_va, y_va = TASKS[task]["xy"](read_split("validation"))
    n_columns = build_pipeline(task, "passthrough").fit(
        X_tr).transform(X_va.head(1)).shape[1]
    metric = "rmse" if task == "regression" else "f1"

    rows = []
    """Piece 1: for name, estimator in tuned_models(task).items():
tuned_models(task) returns a dictionary, a set of labeled items:
python
{
    "decision_tree": <a decision tree with tuned settings>,
    "gradient_boosting": <a gradient boosting model with tuned settings>
}
Round 1:  name = "decision_tree"      estimator = <the tuned tree>
Round 2:  name = "gradient_boosting"  estimator = <the tuned GB>
"""
    for name, estimator in tuned_models(task).items():
        sizes = [None] + [n_columns if n ==
                          "all" else n for n in N_COMPONENTS_TO_TRY]
        for n in sizes:
            reducer = None if n is None else PCA(
                n_components=n, random_state=SEED)
            pipe = build_pipeline(task, clone(estimator),
                                  reducer=reducer).fit(X_tr, y_tr)
            if task == "regression":
                scores = M.regression_metrics(y_va, pipe.predict(X_va))
            else:
                scores = M.classification_metrics(
                    y_va, pipe.predict(X_va), pipe.predict_proba(X_va)[:, 1])
            rows.append({"model": name, "representation": "original" if n is None else "pca",
                         "n_components": n_columns if n is None else n,
                         **{f"val_{k}": v for k, v in scores.items()}})
            label = "original" if n is None else f"PCA {n}"
            print(
                f"[{task}] {name:20s} {label:9s} val_{metric}={scores[metric]:.3f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir(*OUT) /
                 f"{task}_pca_components_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, part), color in zip(table.groupby("model", sort=False), [BLUE, ORANGE]):
        pca_part = part[part["representation"] == "pca"]
        original = part.loc[part["representation"]
                            == "original", f"val_{metric}"].iloc[0]
        ax.plot(pca_part["n_components"], pca_part[f"val_{metric}"], marker="o",
                color=color, label=f"{name} (PCA)")
        ax.axhline(original, color=color, linestyle=":", linewidth=1,
                   label=f"{name} (original features)")
    ax.axvline(chosen_n, color="grey", linestyle="--", linewidth=1,
               label=f"{chosen_n} components (95% variance)")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel(f"Validation {metric.upper()}" + (" (lower is better)" if metric == "rmse"
                                                    else " (higher is better)"))
    ax.set_title(
        f"{task.capitalize()}: validation {metric.upper()} vs number of PCA components")
    ax.legend(fontsize=8)
    save(fig, out_dir(*OUT) / f"{task}_pca_components_curve.png")
    return table


def compare(task, n_components):
    """Same tuned models on original, PCA and (classification only) LDA features."""
    representations = {
        "original": None,
        "pca": PCA(n_components=n_components, random_state=SEED),
    }
    if task == "classification":
        representations["lda"] = LinearDiscriminantAnalysis(n_components=1)

    tables = []
    for representation, reducer in representations.items():
        tables.append(run_supervised(task, tuned_models(task), stage="tuned", plots_for=[],
                                     milestone="milestone2/reduction", reducer=reducer,
                                     representation=representation))

    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out_dir(*OUT) / f"{task}_comparison.csv", index=False)
    return table


def run_reduction():
    summary = {}
    for task in ["regression", "classification"]:
        n = explained_variance(task)
        table = compare(task, n)
        components_curve(task, n)
        summary[task] = n

        metric = "val_rmse" if task == "regression" else "val_f1"
        cols = ["model", "representation", "n_features_into_model", "fit_seconds",
                "cv_" + metric[4:] + "_mean", metric]
        print(table[[c for c in cols if c in table.columns]].round(
            3).to_string(index=False))

    plot_lda_projection()
    (out_dir(*OUT) / "pca_components_chosen.json").write_text(
        json.dumps({"rule": f"smallest n with cumulative explained variance >= {VARIANCE_TO_KEEP}",
                    **summary}, indent=2), encoding="utf-8")
    print(f"Results saved in {out_dir(*OUT)}")