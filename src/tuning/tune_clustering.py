import json
import time

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import ParameterGrid
from src.config import ARTIFACTS_DIR, CONFIG, SEED, out_dir
from src.clustering.baseline import (_scores, build_kmeans_pipeline, load_clustering_data, plot_pca, profile_clusters)
from src.tuning.search_spaces import CLUSTERING

def get_clustering_matrix():
    df, X = load_clustering_data()    # same cleaned data as the baseline
    pipe = build_kmeans_pipeline(4)
    Z = pipe[:-1].fit_transform(X)   # run ONLY prepare + preprocess → 20 columns
    return df, Z


def get_combinations():   #list all 36 combinations 
    return list(ParameterGrid(CLUSTERING["kmeans"]))


def search_kmeans(Z):
    combos = get_combinations()
    rows = []

    for combo in combos:
        model = KMeans(n_clusters=combo["n_clusters"], init=combo["init"],
                       n_init=combo["n_init"], random_state=SEED)

        start = time.perf_counter()
        labels = model.fit_predict(Z)
        fit_seconds = time.perf_counter() - start
        scores = _scores(Z, labels)

        row = {
            "n_clusters": combo["n_clusters"],
            "init": combo["init"],
            "n_init": combo["n_init"],
            "inertia": model.inertia_,
            "fit_seconds": round(fit_seconds, 2),
            "silhouette": scores["silhouette"],
            "davies_bouldin": scores["davies_bouldin"],
            "calinski_harabasz": scores["calinski_harabasz"],
        }
        rows.append(row)
        print(row)

    results = pd.DataFrame(rows) #all combinations + their scores
    results.to_csv(out_dir("milestone2", "clustering") / "kmeans_search_results.csv", index=False)
    return results


def choose_best(results):    # choose the best combination based on silhouette, then Davies-Bouldin, then fit time
    ranked = results.sort_values(
        by=["silhouette", "davies_bouldin", "fit_seconds"],
        ascending=[False, True, True], #false means higher is better for silhouette, true means lower is better for Davies-Bouldin and fit time
    )
    best = ranked.iloc[0]  # take the TOP row after sorting //combo 
    return {
        "n_clusters": int(best["n_clusters"]),
        "init": best["init"],
        "n_init": int(best["n_init"]),
    }


def save_best_settings(best, results):
    best_row = results[(results["n_clusters"] == best["n_clusters"]) &
                       (results["init"] == best["init"]) &
                       (results["n_init"] == best["n_init"])].iloc[0]  # combination row with scores
    info = {
        "algorithm": "kmeans",
        "search_space": CLUSTERING["kmeans"],
        "selection_rule": "highest silhouette, then lowest Davies-Bouldin, then lowest fit time",
        "best_settings": best,
        "best_scores": {"silhouette": float(best_row["silhouette"]),
                        "davies_bouldin": float(best_row["davies_bouldin"]),
                        "calinski_harabasz": float(best_row["calinski_harabasz"])},
    }
    path = out_dir("milestone2", "clustering") / "kmeans_best_settings.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def load_best_settings():
    path = out_dir("milestone2", "clustering") / "kmeans_best_settings.json"
    info = json.loads(path.read_text(encoding="utf-8"))   # read kmeans_best_settings.json
    return info["best_settings"]               # → {"n_clusters": 3, "init": "k-means++", "n_init": 10}


def run_kmeans_tuned():
    best = load_best_settings()
    df, X = load_clustering_data()

    pipe = build_kmeans_pipeline(best["n_clusters"])
    pipe.set_params(model__init=best["init"], model__n_init=best["n_init"])

    start = time.perf_counter()
    labels = pipe.fit_predict(X)
    fit_seconds = time.perf_counter() - start

    Z = pipe[:-1].transform(X)
    scores = _scores(Z, labels)

    (ARTIFACTS_DIR / "clustering").mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ARTIFACTS_DIR / "clustering" / "kmeans_tuned.joblib")

    print("tuned:", best, scores, f"{fit_seconds:.2f}s")
    return df, Z, labels, best, scores, fit_seconds

def describe_tuned(df, Z, labels, best):
    res_dir = out_dir("milestone2", "clustering")
    profile = profile_clusters(df, labels)
    profile.to_csv(res_dir / "kmeans_tuned_cluster_profiles.csv", index=False)
    plot_pca(Z, labels, best["n_clusters"], res_dir / "kmeans_tuned_pca_2d.png")
    return profile

def describe_interpretation_k(df, X, best, k=None):
    """Extra K-Means fit at a second k, for describing the segments only.

    Silhouette and Davies-Bouldin pick the tuned k (2: families vs everyone else); Calinski-Harabasz
    peaks at k = 3, which adds a last-minute short-stay segment. This fit uses the same pipeline and
    tuned init/n_init but is NOT the selected model: it only writes profiles, scores and a plot.
    IsCanceled is not an input; its rate is added to the profile afterwards, as for every cluster."""
    k = k or CONFIG["clustering"]["kmeans"]["interpretation_k"]
    pipe = build_kmeans_pipeline(k)
    pipe.set_params(model__init=best["init"], model__n_init=best["n_init"])
    labels = pipe.fit_predict(X)
    Z = pipe[:-1].transform(X)
    res_dir = out_dir("milestone2", "clustering")
    profile = profile_clusters(df, labels)
    profile.to_csv(res_dir / f"kmeans_k{k}_cluster_profiles.csv", index=False)
    info = {"k": k, "purpose": "interpretation only, not the selected model",
            **{key: float(v) for key, v in _scores(Z, labels).items()}}
    (res_dir / f"kmeans_k{k}_scores.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot_pca(Z, labels, k, res_dir / f"kmeans_k{k}_pca_2d.png", name=f"K-Means (k = {k}, interpretation)")
    return profile

def compare_baseline_tuned(best, scores, fit_seconds):
    base = pd.read_csv(out_dir("milestone1", "clustering") / "baseline_results.csv").iloc[0]
    table = pd.DataFrame([
        {"stage": "baseline", "n_clusters": int(base["k"]), "init": "k-means++", "n_init": 10,
         "silhouette": base["silhouette"], "davies_bouldin": base["davies_bouldin"],
         "calinski_harabasz": base["calinski_harabasz"], "fit_seconds": base["fit_seconds"]},
        {"stage": "tuned", "n_clusters": best["n_clusters"], "init": best["init"], "n_init": best["n_init"],
         "silhouette": scores["silhouette"], "davies_bouldin": scores["davies_bouldin"],
         "calinski_harabasz": scores["calinski_harabasz"], "fit_seconds": round(fit_seconds, 2)},
    ]).round(3)
    table.to_csv(out_dir("milestone2", "clustering") / "kmeans_baseline_vs_tuned.csv", index=False)
    return table


if __name__ == "__main__":
    df, Z = get_clustering_matrix()
    results = search_kmeans(Z)
    print(results.sort_values("silhouette", ascending=False).head(10))
    best = choose_best(results)
    print("BEST:", best)
    print("saved to", save_best_settings(best, results))
    df, Z, labels, best, scores, fit_seconds = run_kmeans_tuned()
    print(describe_tuned(df, Z, labels, best).T)
    print(compare_baseline_tuned(best, scores, fit_seconds))
