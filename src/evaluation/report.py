"""Collects the saved Milestone 1 result tables into outputs/milestone1/results_summary.md."""
import pandas as pd

from src.config import OUTPUTS_DIR, out_dir

M1 = OUTPUTS_DIR / "milestone1"

REG_COLS = {"model": "Model", "cv_mae_mean": "CV MAE", "cv_rmse_mean": "CV RMSE", "cv_r2_mean": "CV R2",
            "val_mae": "Val MAE", "val_rmse": "Val RMSE", "val_r2": "Val R2", "fit_seconds": "Fit (s)"}
CLF_COLS = {"model": "Model", "cv_accuracy_mean": "CV Acc", "cv_f1_mean": "CV F1", "cv_roc_auc_mean": "CV ROC-AUC",
            "val_accuracy": "Val Acc", "val_precision": "Val Prec", "val_recall": "Val Recall", "val_f1": "Val F1",
            "val_roc_auc": "Val ROC-AUC", "val_pr_auc": "Val PR-AUC", "fit_seconds": "Fit (s)"}
CLU_COLS = {"algorithm": "Algorithm", "k": "k", "n_samples": "Rows", "silhouette": "Silhouette",
            "davies_bouldin": "Davies-Bouldin", "calinski_harabasz": "Calinski-Harabasz", "fit_seconds": "Fit (s)"}


def load_table(task: str, cols: dict):
    for milestone in ["milestone2", "milestone1"]:
        path = OUTPUTS_DIR / milestone / task / "baseline_results.csv"
        if path.exists():
            return pd.read_csv(path)[list(cols)].rename(columns=cols).round(3)
    return None


def write_summary() -> str:
    out_dir("milestone1")
    parts = ["# Milestone 1 - baseline results (validation split; test split untouched)", ""]
    for title, task, cols in [("Regression (target: ADR)", "regression", REG_COLS),
                              ("Classification (target: IsCanceled)", "classification", CLF_COLS),
                              ("Clustering (no target)", "clustering", CLU_COLS)]:
        t = load_table(task, cols)
        parts += [f"## {title}", "", t.to_markdown(index=False) if t is not None else "_not run yet_", ""]
    prof = M1 / "clustering" / "kmeans_baseline_cluster_profiles.csv"
    if prof.exists():
        parts += ["### K-Means baseline cluster profiles", "", pd.read_csv(prof).to_markdown(index=False), "",
                  "_post_hoc_cancel_rate_pct is computed after clustering for description only._", ""]
    text = "\n".join(parts)
    (M1 / "results_summary.md").write_text(text, encoding="utf-8")
    return text
