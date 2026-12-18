"""Metric helpers and evaluation plots shared by all tasks (same protocol for every model)."""
import numpy as np
from sklearn.metrics import (accuracy_score, make_scorer, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)

from src.evaluation.plotting import BLUE, ORANGE, SEQUENTIAL, TEXT_2, plt, save

# sklearn scorer names used in cross-validation
# pr = precision-recall; roc = receiver operating characteristic
REGRESSION_CV_SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
CLASSIFICATION_CV_SCORING = {"accuracy": "accuracy",
                             # zero_division=0: a model that never predicts "canceled" scores 0, without warnings
                             "precision": make_scorer(precision_score, zero_division=0),
                             "recall": "recall",
                             "f1": make_scorer(f1_score, zero_division=0),
                             "roc_auc": "roc_auc", "pr_auc": "average_precision"}

#r2 price variation explained by the model, pr_auc area under the precision-recall curve, roc_auc area under the ROC curve
def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"mae": mean_absolute_error(y_true, y_pred), "mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": r2_score(y_true, y_pred)}
    
#"accuracy":  share of all predictions that are right
#"precision": of bookings predicted canceled, how many really were
#"recall":    of bookings that really canceled, how many we caught
#"f1":        balance (harmonic mean) of precision and recall
def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_score is not None and len(np.unique(y_score)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    else:  # constant scores (e.g. dummy model): AUCs are at chance level
        out["roc_auc"] = 0.5
        out["pr_auc"] = float(np.mean(y_true))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}) #TN= true negatives, FP=false positives, FN=false negatives, TP=true positives
    return out


def summarise_cv(cv_result: dict, scoring: dict) -> dict:
    """mean/std of each CV metric; negated sklearn losses are turned back to positive."""
    out = {}
    for name in scoring:
        vals = cv_result[f"test_{name}"]
        if isinstance(scoring[name], str) and scoring[name].startswith("neg_"):
            vals = -vals
        out[f"cv_{name}_mean"] = float(np.mean(vals))
        out[f"cv_{name}_std"] = float(np.std(vals))
    return out


# ----------------------------------------------------------------------------- plots
def plot_regression_diagnostics(y_true, y_pred, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_true, y_pred, s=4, alpha=0.25, color=BLUE, linewidths=0)
    lim = [0, max(np.max(y_true), np.max(y_pred)) * 1.02]
    axes[0].plot(lim, lim, color=ORANGE, lw=1.5, ls="--", label="perfect prediction")
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("actual ADR")
    axes[0].set_ylabel("predicted ADR")
    axes[0].legend(loc="upper left")
    axes[0].set_title("Predicted vs actual (validation)")
    # graph 2 : how errors are distributed around zero (residuals) -> should be symmetric and centered around zero
    resid = np.asarray(y_true) - np.asarray(y_pred)
    axes[1].hist(resid, bins=80, color=BLUE)
    axes[1].axvline(0, color=ORANGE, lw=1.5, ls="--")
    axes[1].set_xlabel("residual (actual - predicted)")
    axes[1].set_ylabel("bookings")
    axes[1].set_title("Residual distribution (validation)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap=SEQUENTIAL)
    ax.grid(False)
    labels = ["Not canceled", "Canceled"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.0%} of row)", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#0b0b0b", fontsize=9)
    ax.set_title(title)
    return save(fig, path)


def plot_roc_pr(y_true, y_score, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    axes[0].plot(fpr, tpr, color=BLUE, label=f"model (AUC {roc_auc_score(y_true, y_score):.3f})")
    axes[0].plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--", label="random (0.5)")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate (recall)")
    axes[0].set_title("ROC curve (validation)")
    axes[0].legend(loc="lower right")
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    base = float(np.mean(y_true))
    axes[1].plot(rec, prec, color=BLUE, label=f"model (AP {average_precision_score(y_true, y_score):.3f})")
    axes[1].axhline(base, color=TEXT_2, lw=1, ls="--", label=f"no-skill ({base:.2f})")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall curve (validation)")
    axes[1].legend(loc="upper right")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, path)
