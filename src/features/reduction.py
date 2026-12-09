import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


from src.config import SEED, out_dir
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
    path = out_dir("milestone2", task) / "best_settings.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python main.py tune --task {task}` first.")
    settings = json.loads(path.read_text(encoding="utf-8"))
    chosen = {name: settings[name] for name in MODELS_TO_COMPARE[task]}
    return build_tuned_models(task, chosen)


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
