"""CSE382 City Hotel (H2) project - command-line interface.

Run from the project root, e.g.  python main.py milestone1
"""
import argparse
import json


def cmd_split(args):
    from src.data.split import make_split
    make_split(overwrite=args.overwrite)


def cmd_analyze(args):
    from src.data.explore import run_eda
    run_eda()


def cmd_train(args):
    if args.task == "regression":
        from src.regression.models import run_baselines
    else:
        from src.classification.models import run_baselines
    table = run_baselines(args.model)
    print(table.round(3).to_string(index=False))


def cmd_tune(args):
    from src.tuning.tune import run_tuning
    table = run_tuning(args.task)
    print(table.round(3).to_string(index=False))


def cmd_evaluate(args):
    """Print saved baseline and tuned results together; does not retrain anything."""
    from src.config import OUTPUTS_DIR
    import pandas as pd

    tables = []
    for stage in ["baseline", "tuned"]:
        for milestone in ["milestone2", "milestone1"]:
            path = OUTPUTS_DIR / milestone / args.task / f"{stage}_results.csv"
            if path.exists():
                print(f"{stage}: {path}")
                tables.append(pd.read_csv(path))
                break
    if not tables:
        print(f"No results yet. Run: py main.py train --task {args.task}")
        return

    table = pd.concat(tables, ignore_index=True)
    if args.model != "all":
        table = table[table["model"] == args.model]

    if args.task == "regression":
        table = table.sort_values("val_rmse")
    elif args.task == "classification":
        table = table.sort_values("val_f1", ascending=False)
    print(table.round(3).to_string(index=False))


def cmd_final(args):
    """Choose the final model, score the test set once, save it for predict."""
    from src.evaluation.final import run_final
    run_final(args.task)


def cmd_predict(args):
    from src.inference.predict import run_cli
    run_cli()


def cmd_cluster(args):
    if args.algorithm == "agglomerative":
        from src.clustering.agglomerative import run_agglomerative
        out = run_agglomerative()
        print(out["comparison"].round(3).to_string(index=False))
        print(out["tuned_profile"].to_string(index=False))
        return
    if args.algorithm == "gmm":
        from src.clustering.gmm import run_gmm_all
        out = run_gmm_all()
        print(out["comparison"].round(3).to_string(index=False))
        print(out["tuned"]["profile"].to_string(index=False))
        return
    from src.clustering.baseline import run_kmeans_baseline
    out = run_kmeans_baseline()
    print(json.dumps({k: v for k, v in out["result"].items(
    ) if not isinstance(v, (dict, list))}, indent=2))
    print(out["profile"].to_string(index=False))
    from src.tuning import tune_clustering as T
    df, Z = T.get_clustering_matrix()
    results = T.search_kmeans(Z)
    best = T.choose_best(results)
    T.save_best_settings(best, results)
    df, Z, labels, best, scores, fit_seconds = T.run_kmeans_tuned()
    print(T.describe_tuned(df, Z, labels, best).to_string(index=False))
    print(T.compare_baseline_tuned(best, scores, fit_seconds).to_string(index=False))
    print("\nInterpretation view (not the selected model):")
    print(T.describe_interpretation_k(df, T.load_clustering_data()[1], best).to_string(index=False))

def cmd_milestone1(args):
    """split -> regression + classification baselines -> K-Means baseline -> results summary."""
    from src.data.split import make_split
    from src.regression.models import run_baselines as run_reg
    from src.classification.models import run_baselines as run_clf
    from src.clustering.baseline import run_kmeans_baseline
    from src.evaluation.report import write_summary
    make_split()
    run_reg()
    run_clf()
    run_kmeans_baseline()
    print(write_summary())


def cmd_reduce(args):
    """PCA explained variance + original vs PCA vs LDA comparison."""
    from src.features.reduction import run_reduction
    run_reduction()


def build_parser():
    parser = argparse.ArgumentParser(
        description="CSE382 City Hotel ML project")
    sub = parser.add_subparsers(dest="command", required=True)

    split = sub.add_parser(
        "split", help="Clean, deduplicate and write train/validation/test")
    split.add_argument("--overwrite", action="store_true")
    split.set_defaults(func=cmd_split)

    sub.add_parser("analyze", help="Dataset info and EDA").set_defaults(
        func=cmd_analyze)

    train = sub.add_parser("train", help="Train baseline models")
    train.add_argument(
        "--task", choices=["regression", "classification"], required=True)
    train.add_argument("--model", default="all")
    train.set_defaults(func=cmd_train)

    tune = sub.add_parser("tune", help="Tune a model")
    tune.add_argument(
        "--task", choices=["regression", "classification"], required=True)
    tune.set_defaults(func=cmd_tune)

    evaluate = sub.add_parser("evaluate", help="Show saved results")
    evaluate.add_argument(
        "--task", choices=["regression", "classification", "clustering"], required=True)
    evaluate.add_argument("--model", default="all")
    evaluate.set_defaults(func=cmd_evaluate)

    predict = sub.add_parser("predict", help="Predict with a saved model")
    predict.set_defaults(func=cmd_predict)

    cluster = sub.add_parser("cluster", help="Clustering analysis")
    cluster.add_argument(
        "--algorithm", choices=["kmeans", "agglomerative", "gmm"], default="kmeans")
    cluster.set_defaults(func=cmd_cluster)

    sub.add_parser("milestone1", help="Run every Milestone 1 step").set_defaults(
        func=cmd_milestone1)
    final = sub.add_parser(
        "final", help="Choose the final model, test it once, save it")
    final.add_argument(
        "--task", choices=["regression", "classification"], required=True)
    final.set_defaults(func=cmd_final)

    sub.add_parser(
        "reduce", help="PCA / LDA experiments").set_defaults(func=cmd_reduce)

    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
