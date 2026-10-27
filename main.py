import argparse


def cmd_analyze(args):
    print("analyze: not implemented yet")

def cmd_train(args):
    print(f"train: task={args.task}, model={args.model} (not implemented yet)")
    
def cmd_tune(args):
    print(f"tune: task={args.task}, model={args.model} (not implemented yet)")

def cmd_evaluate(args):
    print(f"evaluate: task={args.task}, model={args.model} (not implemented yet)")

def cmd_predict(args):
    print(f"predict: task={args.task}, (not implemented yet)")

def cmd_cluster(args):
    print(f"cluster: algorithm={args.algorithm} (not implemented yet)")

def build_parser():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel ML project")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Dataset info and EDA")
    analyze.set_defaults(func=cmd_analyze)
    
    train = sub.add_parser("train", help="Train a model")
    train.add_argument("--task", choices=["regression", "classification"], required=True)
    train.add_argument("--model", default="all")
    train.set_defaults(func=cmd_train)
    
    tune = sub.add_parser("tune", help="Tune a model")
    tune.add_argument("--task", choices=["regression", "classification"], required=True)
    tune.add_argument("--model", default="all")
    tune.set_defaults(func=cmd_tune)

    evaluate = sub.add_parser("evaluate", help="Evaluate a model")
    evaluate.add_argument("--task", choices=["regression", "classification"], required=True)
    evaluate.add_argument("--model", default="all")
    evaluate.set_defaults(func=cmd_evaluate)

    predict = sub.add_parser("predict", help="Make predictions with a model")
    predict.add_argument("--task", choices=["regression", "classification"], required=True)
    predict.set_defaults(func=cmd_predict)

    cluster = sub.add_parser("cluster", help="Cluster data Analysis")
    cluster.add_argument("--algorithm", choices=["kmeans", "agglomerative", "dbscan", "gmm"], default="kmeans")
    cluster.set_defaults(func=cmd_cluster)

    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()