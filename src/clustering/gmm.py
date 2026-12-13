"""Gaussian Mixture Model clustering: baseline + tuned (Milestone 2).

Run with:  py -m src.clustering.gmm
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.clustering.baseline import _scores, load_clustering_data, plot_pca, profile_clusters
from src.config import ARTIFACTS_DIR, CONFIG, SEED, out_dir
from src.features.engineering import prepare
from src.features.feature_sets import CLUSTERING_CATEGORICAL, CLUSTERING_NUMERIC
from src.preprocessing.builders import build_preprocessor
from src.tuning.search_spaces import CLUSTERING as SEARCH

CFG = CONFIG["clustering"]["gmm"]


# ---------------------------------------------------------------- pipeline
def build_gmm_pipeline(k: int, covariance_type: str = None) -> Pipeline:
    """prepare -> preprocess (log/scale/one-hot) -> GaussianMixture."""
    return Pipeline([
        ("prepare", FunctionTransformer(prepare)),
        ("preprocess", build_preprocessor(
            CLUSTERING_NUMERIC, CLUSTERING_CATEGORICAL)),
        ("model", GaussianMixture(
            n_components=k,
            covariance_type=covariance_type or CFG["covariance_type"],
            init_params="kmeans",
            n_init=CFG["n_init"],
            max_iter=CFG["max_iter"],
            tol=CFG["tol"],
            reg_covar=CFG["reg_covar"],
            random_state=SEED,
        )),
    ])


# ---------------------------------------------------------------- one fit (baseline or tuned)
def run_gmm(k=None, covariance_type=None, stage="baseline") -> dict:
    k = k or CFG["baseline_k"]
    covariance_type = covariance_type or CFG["covariance_type"]
    df, X = load_clustering_data()
    print(
        f"[clustering] GMM {stage} k={k} ({covariance_type}) on {len(X):,} bookings ...", flush=True)

    # 1. fit: prepare -> preprocess -> K-Means init -> E/M until converged (x n_init)
    pipe = build_gmm_pipeline(k, covariance_type)
    t0 = time.perf_counter()
    labels = pipe.fit_predict(X)
    fit_seconds = time.perf_counter() - t0

    # 2. pull out the preprocessed data and the fitted GMM
    Z = pipe[:-1].transform(X)
    gmm = pipe[-1]
    # responsibilities: one row per booking, one column per cluster
    proba = gmm.predict_proba(Z)

    # 3. collect the numbers
    result = {
        "algorithm": "gmm", "stage": stage, "k": k,
        "n_samples": len(X), "n_features_after_preprocessing": Z.shape[1],
        "fit_seconds": round(fit_seconds, 3),
        # silhouette, Davies-Bouldin, Calinski-Harabasz
        **_scores(Z, labels),
        "bic": float(gmm.bic(Z)),
        "aic": float(gmm.aic(Z)),
        "avg_log_likelihood": float(gmm.score(Z)),
        "converged": bool(gmm.converged_),
        "n_iter": int(gmm.n_iter_),
        "mean_max_proba": float(proba.max(axis=1).mean()),
        "hyperparameters": {
            "n_components": k, "covariance_type": gmm.covariance_type, "init_params": "kmeans",
            "n_init": CFG["n_init"], "max_iter": CFG["max_iter"], "tol": CFG["tol"],
            "reg_covar": CFG["reg_covar"], "random_state": SEED,
        },
        "numeric_features": CLUSTERING_NUMERIC, "categorical_features": CLUSTERING_CATEGORICAL,
    }
    out = {"result": result, "labels": labels, "Z": Z, "pipe": pipe, "df": df}
    out["profile"] = save_gmm_run(out, stage)
    return out


def run_gmm_baseline() -> dict:
    # k and covariance_type come from config.yaml
    return run_gmm(stage="baseline")


# ---------------------------------------------------------------- saving
def save_gmm_run(run: dict, stage: str) -> pd.DataFrame:
    """Save results JSON, cluster profiles, PCA plot and model for one GMM run."""
    res_dir = out_dir("milestone2", "clustering")
    result, labels, Z, df = run["result"], run["labels"], run["Z"], run["df"]

    # 1. the numbers
    (res_dir / f"gmm_{stage}_run.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")

    # 2. what each cluster means (cancel rate is post-hoc description only, not used to fit)
    profile = profile_clusters(df, labels)
    profile.to_csv(res_dir / f"gmm_{stage}_cluster_profiles.csv", index=False)

    # 3. 2-D picture of the clusters
    cov = result["hyperparameters"]["covariance_type"]
    plot_pca(Z, labels, result["k"], res_dir /
             f"gmm_{stage}_pca_2d.png", name=f"GMM ({cov})")

    # 4. the fitted model
    ARTIFACTS_DIR.joinpath("clustering").mkdir(parents=True, exist_ok=True)
    joblib.dump(run["pipe"], ARTIFACTS_DIR /
                "clustering" / f"gmm_{stage}.joblib")
    return profile


# ---------------------------------------------------------------- tuning
def tune_gmm_grid(df=None, X=None) -> pd.DataFrame:
    """Fit every (covariance_type, k) combination and record internal scores. No labels used."""
    if X is None:
        df, X = load_clustering_data()
    space = SEARCH["gmm"]
    rows = []

    for cov in space["covariance_type"]:
        for k in space["n_components"]:
            pipe = build_gmm_pipeline(k, cov)
            t0 = time.perf_counter()
            labels = pipe.fit_predict(X)
            fit_seconds = time.perf_counter() - t0

            Z = pipe[:-1].transform(X)
            gmm = pipe[-1]
            # fraction of bookings in each cluster
            shares = np.bincount(labels, minlength=k) / len(labels)

            row = {"covariance_type": cov, "k": k,
                   "bic": float(gmm.bic(Z)), "aic": float(gmm.aic(Z)),
                   "min_cluster_share": float(shares.min()),
                   "converged": bool(gmm.converged_), "n_iter": int(gmm.n_iter_),
                   "fit_seconds": round(fit_seconds, 3)}
            # silhouette needs at least 2 clusters actually used
            if len(np.unique(labels)) > 1:
                row.update(_scores(Z, labels))
            rows.append(row)
            print(f"  {cov:9s} k={k}  BIC={row['bic']:,.0f}  "
                  f"sil={row.get('silhouette', float('nan')):.3f}  min_share={row['min_cluster_share']:.1%}",
                  flush=True)

    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir("milestone2", "clustering") /
                "gmm_tuning_grid.csv", index=False)
    return grid


def select_best(grid: pd.DataFrame) -> pd.Series:
    """Lowest BIC among converged configs where every cluster has >= min_cluster_share of bookings."""
    ok = grid[grid["converged"] & (
        grid["min_cluster_share"] >= CFG["min_cluster_share"])]
    if ok.empty:
        raise ValueError(
            "No GMM configuration passed the filters - look at gmm_tuning_grid.csv")
    return ok.sort_values(["bic", "silhouette"], ascending=[True, False]).iloc[0]


def run_gmm_tuned(grid: pd.DataFrame = None) -> dict:
    if grid is None:
        grid = tune_gmm_grid()
    best = select_best(grid)
    k, cov = int(best["k"]), str(best["covariance_type"])
    print(
        f"[clustering] GMM best: {cov}, k={k} (BIC {best['bic']:,.0f})", flush=True)

    # mark the winner in the grid file, so the report shows what was chosen
    grid["selected"] = (grid["k"] == k) & (grid["covariance_type"] == cov)
    grid.to_csv(out_dir("milestone2", "clustering") /
                "gmm_tuning_grid.csv", index=False)

    return run_gmm(k, cov, stage="tuned")


# ---------------------------------------------------------------- comparison + entry point
COMPARE_COLS = ["stage", "k", "covariance_type", "silhouette", "davies_bouldin", "calinski_harabasz",
                "bic", "aic", "avg_log_likelihood", "mean_max_proba", "converged", "n_iter", "fit_seconds"]


def compare_baseline_tuned(base: dict, tuned: dict) -> pd.DataFrame:
    rows = []
    for run in (base, tuned):
        r = {**run["result"], "covariance_type": run["result"]
             ["hyperparameters"]["covariance_type"]}
        rows.append({c: r.get(c) for c in COMPARE_COLS})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir("milestone2", "clustering") /
                 "gmm_baseline_vs_tuned.csv", index=False)
    return table


def run_gmm_all() -> dict:
    """Baseline -> grid search -> tuned -> comparison. Used by `py main.py cluster --algorithm gmm`."""
    base = run_gmm_baseline()
    grid = tune_gmm_grid()
    tuned = run_gmm_tuned(grid)
    table = compare_baseline_tuned(base, tuned)
    return {"baseline": base, "grid": grid, "tuned": tuned, "comparison": table}


if __name__ == "__main__":
    out = run_gmm_all()
    print(out["comparison"].T)
    print(out["tuned"]["profile"].T)
