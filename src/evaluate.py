from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import boosted_trees
import logistic_regression
import random_forest
from preprocessing import link_groups

N_BOOT = 1000

# Each model loads the test set through its own script, so its features match training.
MODELS = {
    "Logistic regression (temporal)": ("models/logistic_regression.joblib", logistic_regression.load_split),
    "Logistic regression (random)": ("models/logistic_regression_random.joblib", logistic_regression.load_split),
    "XGBoost (temporal)": ("models/boosted_trees.joblib", boosted_trees.load_split),
    "XGBoost (random)": ("models/boosted_trees_random.joblib", boosted_trees.load_split),
    "Random forest (temporal)": ("models/random_forest.joblib", random_forest.load_split),
    "Random forest (random)": ("models/random_forest_random.joblib", random_forest.load_split),
}


def main():
    # Score every 2025 test appeal with each model.
    scores = {}
    for name, (path, load_split) in MODELS.items():
        features, target = load_split("test")
        scores[name] = joblib.load(path)["pipeline"].predict_proba(features)[:, 1]
    target = target.to_numpy()

    # Appeals linked by parcel or shared case are drawn together as one group.
    ids = pd.read_csv("data/processed/test.csv", usecols=["pin", "case_no", "year"], dtype=str)
    _, groups = np.unique(link_groups(ids), return_inverse=True)
    n_groups = groups.max() + 1

    # Each sample redraws the groups with replacement. A row's weight is how many
    # times its group was drawn, which counts it that many times in the AP.
    rng = np.random.default_rng(0)
    boot = {name: [] for name in scores}
    for _ in range(N_BOOT):
        weight = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)[groups]
        for name, score in scores.items():
            boot[name].append(average_precision_score(target, score, sample_weight=weight))

    ap = {name: average_precision_score(target, score) for name, score in scores.items()}
    names = sorted(ap, key=lambda name: ap[name], reverse=True)

    print(f"Baseline AP: {target.mean():.3f}\n")
    for name in names:
        low, high = np.percentile(boot[name], [2.5, 97.5])
        print(f"{name:<32} AP {ap[name]:.3f}  (95% interval {low:.3f} to {high:.3f})")

    print()
    for better, worse in combinations(names, 2):
        low, high = np.percentile(np.subtract(boot[better], boot[worse]), [2.5, 97.5])
        verdict = "significant" if low > 0 else "not significant"
        print(f"{better} vs {worse}: gap {ap[better] - ap[worse]:+.3f}  (95% interval {low:+.3f} to {high:+.3f})  {verdict}")


if __name__ == "__main__":
    main()
