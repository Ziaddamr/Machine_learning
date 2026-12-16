
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

from src.config import ARTIFACTS_DIR, CONFIG, SEED, out_dir
from src.data.load import load_raw
from src.evaluation.plotting import BLUE, ORANGE, PALETTE, plt, save
from src.features.engineering import prepare
from src.features.feature_sets import CLUSTERING_CATEGORICAL, CLUSTERING_NUMERIC, get_X_clustering
from src.preprocessing.builders import build_preprocessor
from src.preprocessing.cleaning import drop_invalid_rows

CFG = CONFIG["clustering"]["kmeans"]


def _scores(Z, labels) -> dict:   #Z is the data after preprocessing (the 19 scaled columns)
    return {
        "silhouette": float(silhouette_score(Z, labels, sample_size=min(CFG["silhouette_sample_size"], len(Z)), random_state=SEED)),
        # is each point closer to its own cluster than to others? (higher better)
        "davies_bouldin": float(davies_bouldin_score(Z, labels)), # how much clusters overlap their closest neighbor (lower better)
        "calinski_harabasz": float(calinski_harabasz_score(Z, labels)), # between-cluster spread / within-cluster spread (higher better)
    }


def load_clustering_data():
    df = drop_invalid_rows(load_raw())    # load + remove invalid/duplicate rows
    X = get_X_clustering(df)    # keep input columns only (IsCanceled dropped, unsupervised)
    return df, X


def build_kmeans_pipeline(k: int) -> Pipeline:
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([
        ("prepare", FunctionTransformer(prepare)), # fill missing Children, create TotalNights/TotalGuests
        ("preprocess", build_preprocessor(CLUSTERING_NUMERIC, CLUSTERING_CATEGORICAL)),  # scale numeric, one-hot categorical -> 19 cols
        ("model", KMeans(n_clusters=k, n_init=10, random_state=SEED)),    # 10 restarts, keep best
    ])


def profile_clusters(df: pd.DataFrame, labels) -> pd.DataFrame:  # describe each cluster (averages + top categories)
    d = prepare(df).assign(cluster=labels)                  # add cluster number to each booking
    prof = d.groupby("cluster").agg(
        n_bookings=("ADR", "size"),
        mean_lead_time=("LeadTime", "mean"),
        mean_nights=("TotalNights", "mean"),
        mean_guests=("TotalGuests", "mean"),
        pct_with_children=("Children", lambda s: (s > 0).mean() * 100),
        mean_adr=("ADR", "mean"),
        pct_repeated_guest=("IsRepeatedGuest", lambda s: s.mean() * 100),
    )
    prof["pct_of_bookings"] = prof["n_bookings"] / len(d) * 100
    for col in CLUSTERING_CATEGORICAL:
        mode = d.groupby("cluster")[col].agg(lambda s: s.value_counts().index[0])    #   most common value
        share = d.groupby("cluster")[col].agg(lambda s: s.value_counts(normalize=True).iloc[0] * 100)
        prof[f"top_{col}"] = mode + " (" + share.round(0).astype(int).astype(str) + "%)"
    # descriptive only - NOT used to fit or choose the clustering
    prof["post_hoc_cancel_rate_pct"] = d.groupby("cluster")["IsCanceled"].mean() * 100
    return prof.round(1).reset_index()


def run_kmeans_baseline(k=None) -> dict:
    k = k or CFG["baseline_k"]
    res_dir = out_dir("milestone1", "clustering")
    df, X = load_clustering_data()
    print(f"[clustering] K-Means baseline k={k} on {len(X):,} bookings ...", flush=True)

    pipe = build_kmeans_pipeline(k)
    t0 = time.perf_counter()
    labels = pipe.fit_predict(X)
    fit_seconds = time.perf_counter() - t0
    Z = pipe[:-1].transform(X)

    result = {"algorithm": "kmeans", "stage": "baseline", "k": k, "n_samples": len(X),
              "n_features_after_preprocessing": Z.shape[1], "inertia": float(pipe[-1].inertia_),
              "fit_seconds": round(fit_seconds, 3), **_scores(Z, labels),
              "hyperparameters": {"n_clusters": k, "n_init": 10, "init": "k-means++", "random_state": SEED},
              "numeric_features": CLUSTERING_NUMERIC, "categorical_features": CLUSTERING_CATEGORICAL}
    (res_dir / "kmeans_baseline_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame([{k_: v for k_, v in result.items() if not isinstance(v, (dict, list))}]).to_csv(
        res_dir / "baseline_results.csv", index=False)

    profile = profile_clusters(df, labels)
    profile.to_csv(res_dir / "kmeans_baseline_cluster_profiles.csv", index=False)

    scan = preliminary_k_scan(Z)
    scan.to_csv(res_dir / "kmeans_preliminary_k_scan.csv", index=False)
    plot_k_scan(scan, k, res_dir / "kmeans_preliminary_k_scan.png")
    plot_pca(Z, labels, k, res_dir / "kmeans_baseline_pca_2d.png")

    ARTIFACTS_DIR.joinpath("clustering").mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ARTIFACTS_DIR / "clustering" / "kmeans_baseline.joblib")
    return {"result": result, "profile": profile, "scan": scan}


def preliminary_k_scan(Z) -> pd.DataFrame:
    """Quick look at k = 2..8 with internal criteria only (elbow, silhouette, DB).
    Proper optimisation of K-Means + the other algorithms is Milestone 2."""
    rows = []
    for k in CFG["k_scan"]:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, **_scores(Z, km.labels_)})
    return pd.DataFrame(rows)


def plot_k_scan(scan, chosen_k, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, col, title in zip(axes, ["inertia", "silhouette", "davies_bouldin"],
                              ["Inertia (elbow) - lower is tighter", "Silhouette - higher is better",
                               "Davies-Bouldin - lower is better"]):
        ax.plot(scan["k"], scan[col], color=BLUE, marker="o", markersize=5)
        ax.axvline(chosen_k, color=ORANGE, ls="--", lw=1.5, label=f"baseline k={chosen_k}")
        ax.set_title(title)
        ax.set_xlabel("k (number of clusters)")
        ax.set_xticks(scan["k"])
    axes[0].legend()
    fig.suptitle("K-Means preliminary k scan (internal criteria only, no labels)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_pca(Z, labels, k, path, n_points=8000, name="K-Means"):  # draw clusters in 2-D
    pca = PCA(n_components=2, random_state=SEED).fit(Z)          # learn 2 main directions from all data
    rng = np.random.default_rng(SEED)                            # random generator (same picks every run)
    idx = rng.choice(len(Z), size=min(n_points, len(Z)), replace=False)  # pick 8,000 random bookings, no repeats
    P = pca.transform(Z[idx])                                    # 19 columns -> 2 (x, y)
    fig, ax = plt.subplots(figsize=(7, 5.5))                     # empty chart
    for c in range(k):                                          
        m = labels[idx] == c                                     #   select its points
        ax.scatter(P[m, 0], P[m, 1], s=8, alpha=0.5, color=PALETTE[c % len(PALETTE)], linewidths=0,
                   label=f"cluster {c}")                         #   draw them in their own color
    ev = pca.explained_variance_ratio_                           # % info kept by each axis (32% + 21%)
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")              # x-axis label with %
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variance)")              # y-axis label with %
    ax.legend(markerscale=2.5, loc="best")                       # color key
    ax.set_title(f"{name} (k={k}) clusters in PCA 2-D projection\n(random sample of {len(idx):,} bookings)")  # title
    return save(fig, path)                                      


if __name__ == "__main__":
    out = run_kmeans_baseline()
    print(json.dumps({k: v for k, v in out["result"].items() if not isinstance(v, (dict, list))}, indent=2))
    print(out["profile"].T)
    print(out["scan"])
