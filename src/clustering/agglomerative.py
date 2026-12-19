import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from src.clustering.baseline import load_clustering_data
from src.config import CONFIG, SEED
from src.features.engineering import prepare
from src.features.feature_sets import CLUSTERING_CATEGORICAL, CLUSTERING_NUMERIC
from src.preprocessing.builders import build_preprocessor
import json
import time
from sklearn.cluster import AgglomerativeClustering
from src.clustering.baseline import _scores, load_clustering_data ,plot_pca, profile_clusters 
from src.config import CONFIG, SEED, out_dir   
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from src.evaluation.plotting import BLUE, ORANGE, plt, save                       
from src.tuning.search_spaces import CLUSTERING as SPACES

CFG = CONFIG["clustering"]["agglomerative"]


def load_agglomerative_sample():
    # Same cleaned data and same 9 clustering variables as K-Means, 5 numeric(LeadTime, TotalNights, TotalGuests, Children, ADR) + 4 categorical(MarketSegment, CustomerType, DepositType, IsRepeatedGuest)
    df, X = load_clustering_data()
     # Feature engineering + scaling/one-hot, FITTED on all ~53k rows  , tranformer is a wrapper function that  makes it a worker 
     # -> scaling is identical to K-Means, so the comparison is fair
     #prep learns the scaling parameters from all rows, then transforms the sampled rows (not fitted on the sample)
    prep = Pipeline([
        ("prepare", FunctionTransformer(prepare)),
        ("preprocess", build_preprocessor(CLUSTERING_NUMERIC, CLUSTERING_CATEGORICAL)),
    ]).fit(X)

    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(X), size=min(CFG["sample_size"], len(X)), replace=False)) 
    Z = prep.transform(X.iloc[idx]) 
    return df.iloc[idx], Z, prep


def run_agglomerative_baseline() -> dict:
    k, linkage = CFG["baseline_k"], CFG["baseline_linkage"]
    res_dir = out_dir("milestone2", "clustering")
    df_s, Z, _ = load_agglomerative_sample() # df_s is the sampled dataframe, Z is the preprocessed feature matrix(10k rows)
    print(f"[clustering] Agglomerative baseline k={k}, linkage={linkage} on {len(Z):,} sampled bookings ...",
          flush=True)

    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    t0 = time.perf_counter()
    labels = model.fit_predict(Z)
    fit_seconds = time.perf_counter() - t0
   #Silhouette (−1 to 1, higher is better): is each booking closer to its own cluster than to the next one?
   #Davies-Bouldin (lower is better): how much each cluster overlaps its nearest neighbor.
   #Calinski-Harabasz (higher is better): spread between clusters ÷ spread inside clusters.
    result = {"algorithm": "agglomerative", "stage": "baseline", "k": k, "n_samples": len(Z),
              "n_features_after_preprocessing": Z.shape[1], "fit_seconds": round(fit_seconds, 3),
              **_scores(Z, labels),
              "hyperparameters": {"n_clusters": k, "linkage": linkage, "metric": "euclidean"},
              "sampling": {"sample_size": len(Z), "random_state": SEED,
                           "note": "seeded random subset; preprocessing fitted on all rows"}}
    (res_dir / "agglomerative_baseline_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {"result": result, "labels": labels, "df_sample": df_s, "Z": Z}


def plot_dendrogram(Z, path, k_line=None, method="ward", p=30):
    """Ward tree of the same sample (SciPy builds it; sklearn cannot draw it). Truncated to the top p branches."""
    k_line = k_line or CFG["baseline_k"]
    L = scipy_linkage(Z, method=method)

    # cut height that leaves exactly k_line clusters: between the k-th and (k-1)-th last merges
    cut = (L[-k_line, 2] + L[-(k_line - 1), 2]) / 2

    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(L, truncate_mode="lastp", p=p, show_leaf_counts=True, leaf_rotation=90,
               color_threshold=cut, above_threshold_color="grey", ax=ax)
    ax.axhline(cut, color=ORANGE, ls="--", lw=1.5, label=f"cut for k={k_line}")
    ax.set_title(f"Agglomerative ({method}) dendrogram, top {p} branches\n"
                 f"(seeded sample of {len(Z):,} bookings)")
    ax.set_xlabel("cluster (number of bookings in brackets)")
    ax.set_ylabel("merge distance")
    ax.legend()
    save(fig, path)

    # merge heights for the last 10 merges -> big jumps suggest a natural k
    heights = L[-10:, 2][::-1]
    return L, {k: round(float(h), 2) for k, h in zip(range(2, 12), heights)}


def tune_agglomerative() -> dict:
    res_dir = out_dir("milestone2", "clustering")
    df_s, Z, _ = load_agglomerative_sample()
    print(f"[clustering] Agglomerative tuning on {len(Z):,} sampled bookings ...", flush=True)
   # ward: minimizes the increase in variance. It tends to give compact, balanced clusters.
   #complete: the distance between the farthest points of the two clusters.
   #average: the average distance between all pairs.
    rows = []
    space = SPACES["agglomerative"]
    for linkage in space["linkage"]:
        for k in space["n_clusters"]:
            t0 = time.perf_counter()
            labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(Z)
            secs = time.perf_counter() - t0
            smallest = np.bincount(labels).min() / len(labels)
            row = {"linkage": linkage, "k": k, "fit_seconds": round(secs, 3),
                   "smallest_cluster_share": round(float(smallest), 4), **_scores(Z, labels)}
            rows.append(row)
            print(f"  {linkage:>8}  k={k}  sil={row['silhouette']:.3f}  "
                  f"DB={row['davies_bouldin']:.3f}  smallest={smallest:.1%}", flush=True)
            
    # Selection rule: every cluster >= 1% of the sample, then highest silhouette, then lowest DB
    grid = pd.DataFrame(rows)
    grid["selectable"] = grid["smallest_cluster_share"] >= CFG["min_cluster_share"]
    grid = grid.sort_values(["selectable", "silhouette", "davies_bouldin"],
                            ascending=[False, False, True]).reset_index(drop=True)
    grid.to_csv(res_dir / "agglomerative_tuning_grid.csv", index=False)

    best = grid.iloc[0]
    tuned = save_agglomerative_tuned(best.to_dict())
    return {"grid": grid, "best": best.to_dict(), "tuned": tuned}


def save_agglomerative_tuned(best: dict) -> dict:
    res_dir = out_dir("milestone2", "clustering")
    df_s, Z, _ = load_agglomerative_sample()
    k, linkage = int(best["k"]), str(best["linkage"])

    t0 = time.perf_counter()
    labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(Z)
    fit_seconds = time.perf_counter() - t0

    result = {"algorithm": "agglomerative", "stage": "tuned", "k": k, "n_samples": len(Z),
              "n_features_after_preprocessing": Z.shape[1], "fit_seconds": round(fit_seconds, 3),
              **_scores(Z, labels),
              "hyperparameters": {"n_clusters": k, "linkage": linkage, "metric": "euclidean"},
              "search_space": {"n_clusters": SPACES["agglomerative"]["n_clusters"], "linkage": SPACES["agglomerative"]["linkage"]},
              "selection_rule": f"highest silhouette, Davies-Bouldin as tie-break, "
                                f"every cluster >= {CFG['min_cluster_share']:.0%} of the sample",
              "sampling": {"sample_size": len(Z), "random_state": SEED}}
    (res_dir / "agglomerative_tuned_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {"result": result, "labels": labels, "df_sample": df_s, "Z": Z}

def describe_agglomerative(run: dict, stage: str) -> pd.DataFrame:
    """Profiles + PCA plot for one run (baseline or tuned). Uses the raw sampled rows, not Z."""
    res_dir = out_dir("milestone2", "clustering")
    k = run["result"]["k"]
    profile = profile_clusters(run["df_sample"], run["labels"])
    profile.to_csv(res_dir / f"agglomerative_{stage}_cluster_profiles.csv", index=False)
    plot_pca(run["Z"], run["labels"], k, res_dir / f"agglomerative_{stage}_pca_2d.png",
             name="Agglomerative")
    return profile

def run_agglomerative() -> dict:
    """Full Agglomerative workflow: baseline -> dendrogram -> tuning grid -> tuned -> profiles + plots."""
    res_dir = out_dir("milestone2", "clustering")

    base = run_agglomerative_baseline()
    base_profile = describe_agglomerative(base, "baseline")
    plot_dendrogram(base["Z"], res_dir / "agglomerative_dendrogram.png")

    tuning = tune_agglomerative()
    tuned_profile = describe_agglomerative(tuning["tuned"], "tuned")

    flat = lambda r: {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
    comparison = pd.DataFrame([flat(base["result"]), flat(tuning["tuned"]["result"])])
    comparison.to_csv(res_dir / "agglomerative_baseline_vs_tuned.csv", index=False)

    return {"comparison": comparison, "grid": tuning["grid"],
            "baseline_profile": base_profile, "tuned_profile": tuned_profile}