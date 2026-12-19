# Search spaces: the setting values ("knobs") tuning is allowed to try for each model.
# RandomizedSearchCV in tune.py picks 10 random combinations from each list below,
# scores each with 3-fold CV on train (RMSE for regression, F1 for classification), keeps the best.
# Linear regression and the dummy models are not here: they have no settings to tune.

REGRESSION = {
    "decision_tree": {                         # 5 x 3 = 15 possible combinations
        # how deep the tree can grow (None = no limit)
        "max_depth": [5, 10, 15, 20, None],
        # min bookings in each final leaf; bigger = less memorising
        "min_samples_leaf": [1, 5, 20],
    },                                         # best: max_depth=None, min_samples_leaf=5
    "random_forest": {                         # 3 x 3 x 3 = 27 combinations
        "max_depth": [10, 20, None],           # how deep each tree can grow
        "n_estimators": [100, 200, 300],       # number of trees in the forest
        # share of columns each split may look at (sqrt = square root of all, 1.0 = all)
        "max_features": ["sqrt", 0.5, 1.0],
        # best: n_estimators=100, max_features=0.5, max_depth=None
    },
    "gradient_boosting": {                     # 3 x 3 x 3 = 27 combinations
        # how big each correction step is (small = slower but careful)
        "learning_rate": [0.05, 0.1, 0.2],
        # number of boosting rounds (trees added one after another)
        "max_iter": [100, 200, 300],
        # max leaves per tree = how complex each tree can be
        "max_leaf_nodes": [15, 31, 63],
        # best: learning_rate=0.1, max_iter=300, max_leaf_nodes=63
    },
}

# Classification: same knobs for the tree models + class_weight, because only 30% of bookings cancel.
CLASSIFICATION = {
    "logistic_regression": {                   # 4 x 2 = 8 combinations
        # smaller C = simpler model (weights kept small, less overfitting)
        "C": [0.01, 0.1, 1, 10],
        # "balanced" = missing a canceller costs more -> higher recall
        "class_weight": [None, "balanced"],
    },                                         # best: C=0.1, balanced
    "decision_tree": {                         # 5 x 3 x 2 = 30 combinations
        "max_depth": [5, 10, 15, 20, None],    # how deep the tree can grow
        # min bookings in each final leaf
        "min_samples_leaf": [1, 5, 20],
        # give the smaller "cancelled" class more weight or not
        "class_weight": [None, "balanced"],
        # best: max_depth=5, min_samples_leaf=1, balanced
    },
    "random_forest": {                         # 3 x 3 x 3 x 2 = 54 combinations
        "max_depth": [10, 20, None],           # how deep each tree can grow
        "n_estimators": [100, 200, 300],       # number of trees
        # share of columns each split may look at
        "max_features": ["sqrt", 0.3, 0.5],
        # give cancellations more weight or not
        "class_weight": [None, "balanced"],
        # best: n_estimators=300, max_depth=20, max_features=0.5, balanced
    },
    "gradient_boosting": {                     # 3 x 3 x 3 x 2 = 54 combinations
        "learning_rate": [0.05, 0.1, 0.2],     # size of each correction step
        "max_iter": [100, 200, 300],           # number of boosting rounds
        "max_leaf_nodes": [15, 31, 63],        # complexity of each tree
        # give cancellations more weight or not
        "class_weight": [None, "balanced"],
        # best: learning_rate=0.05, max_iter=200, max_leaf_nodes=63, balanced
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
