REGRESSION = {
    "decision_tree": {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_leaf": [1, 5, 20],
    },
    "random_forest": {
        "max_depth": [10, 20, None],
        "n_estimators": [100, 200, 300],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    "gradient_boosting": {
        "learning_rate": [0.05, 0.1, 0.2],
        "max_iter": [100, 200, 300],
        "max_leaf_nodes": [15, 31, 63],
    },
}

CLASSIFICATION = {
    "logistic_regression": {
        "C": [0.01, 0.1, 1, 10],
        "class_weight": [None, "balanced"],
    },
    "decision_tree": {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_leaf": [1, 5, 20],
        "class_weight": [None, "balanced"],
    },
    "random_forest": {
        "max_depth": [10, 20, None],
        "n_estimators": [100, 200, 300],
        "max_features": ["sqrt", 0.3, 0.5],
        "class_weight": [None, "balanced"],
    },
    "gradient_boosting": {
        "learning_rate": [0.05, 0.1, 0.2],
        "max_iter": [100, 200, 300],
        "max_leaf_nodes": [15, 31, 63],
        "class_weight": [None, "balanced"],
    },
}
CLUSTERING = {
    "kmeans": {
        "n_clusters": list(range(2, 11)),
        "init": ["k-means++", "random"],
        "n_init": [10, 20],
    },
    "agglomerative": {
        "n_clusters": list(range(2, 9)),
        "linkage": ["ward", "complete", "average"],
    },
    "gmm": {
        "n_components": list(range(2, 9)),
        "covariance_type": ["full", "tied", "diag", "spherical"],
    },
}
