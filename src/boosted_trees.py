import argparse
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


PROCESSED_DIR = Path("data/processed")
MODEL_PATH = Path("models/boosted_trees.joblib")
HISTORY_AND_SALES_FEATURES = [
    "pct_change",
    "nbhd_median_change",
    "relative_change",
    "prev_relative_reduction",
    "has_prior",
    "reassessment_year",
    "has_recent_sale",
    "years_since_sale",
    "sale_ratio",
    "relative_sale_ratio",
]
NUMERIC_FEATURES = ["mailed_bldg", "mailed_land", "mailed_tot", *HISTORY_AND_SALES_FEATURES]
CATEGORICAL_FEATURES = ["class", "township_code", "appeal_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEARNING_RATES = (0.1, 0.2, 0.3)
MAX_DEPTHS = (4, 6, 8)
MIN_CHILD_WEIGHTS = (5, 25, 100)


def load_split(name):
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run src/preprocessing.py with the matching --split first.")

    data = pd.read_csv(
        path,
        usecols=FEATURES + ["target"],
        dtype={column: str for column in CATEGORICAL_FEATURES},
    )
    complete = data.dropna()
    if set(complete["target"].unique()) != {0, 1}:
        raise SystemExit(f"{path} must contain both binary target classes.")
    return complete[FEATURES], complete["target"]


def main():
    train_features, train_target = load_split("train")
    validation_features, validation_target = load_split("validation")

    transform = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    train_encoded = transform.fit_transform(train_features)
    validation_encoded = transform.transform(validation_features)

    best_ap = -1.0
    for rate, depth, weight in product(LEARNING_RATES, MAX_DEPTHS, MIN_CHILD_WEIGHTS):
        candidate = XGBClassifier(
            n_estimators=500,
            early_stopping_rounds=50,
            eval_metric="aucpr",
            learning_rate=rate,
            max_depth=depth,
            min_child_weight=weight,
            tree_method="hist",
            random_state=0,
            n_jobs=-1,
        )
        candidate.fit(
            train_encoded,
            train_target,
            eval_set=[(validation_encoded, validation_target)],
            verbose=False,
        )
        candidate_probabilities = candidate.predict_proba(validation_encoded)[:, 1]
        ap = average_precision_score(validation_target, candidate_probabilities)
        if ap > best_ap:
            best_ap = ap
            best_classifier = candidate
            probabilities = candidate_probabilities

    model = Pipeline([
        ("features", transform),
        ("classifier", best_classifier),
    ])

    precision, recall, thresholds = precision_recall_curve(validation_target, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    denominator = 0.25 * precision + recall
    scores = np.divide(
        1.25 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    threshold = float(thresholds[np.argmax(scores)])
    predictions = probabilities >= threshold
    train_predictions = best_classifier.predict_proba(train_encoded)[:, 1] >= threshold

    params = best_classifier.get_params()
    print(
        f"Selected learning_rate: {params['learning_rate']:g}, "
        f"max_depth: {params['max_depth']}, "
        f"min_child_weight: {params['min_child_weight']}"
    )
    print(f"Validation average precision: {best_ap:.6f}")
    print(f"Validation cutoff: {threshold:.4f}")
    print(f"Training error: {(train_predictions != train_target).mean():.2%}")
    print(f"Validation error: {(predictions != validation_target).mean():.2%}")
    print(f"Precision: {precision_score(validation_target, predictions):.4f}")
    print(f"Recall: {recall_score(validation_target, predictions):.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold}, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


def evaluate_test():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing {MODEL_PATH}. Run this script without --test first.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["pipeline"]
    threshold = bundle["threshold"]
    if list(model.feature_names_in_) != FEATURES:
        raise SystemExit(f"{MODEL_PATH} uses older features. Retrain without --test first.")

    test_features, target = load_split("test")
    probabilities = model.predict_proba(test_features)[:, 1]
    predictions = probabilities >= threshold

    params = model.named_steps["classifier"].get_params()
    print(
        f"Test learning_rate: {params['learning_rate']:g}, "
        f"max_depth: {params['max_depth']}, "
        f"min_child_weight: {params['min_child_weight']}"
    )
    print(f"Saved cutoff: {threshold:.4f}")
    print(f"Test error: {(predictions != target).mean():.2%}")
    print(f"Test average precision: {average_precision_score(target, probabilities):.4f}")
    print(f"Precision: {precision_score(target, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(target, predictions, zero_division=0):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate AppealAssist boosted trees.")
    parser.add_argument("--test", action="store_true", help="Evaluate the saved model on 2025.")
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--original", action="store_true", help="Use only the original 6 features and the grid used for them.")
    args = parser.parse_args()
    if args.split == "random":
        PROCESSED_DIR = PROCESSED_DIR / "random"
        MODEL_PATH = Path("models/boosted_trees_random.joblib")
    if args.original:
        NUMERIC_FEATURES = ["mailed_bldg", "mailed_land", "mailed_tot"]
        FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        LEARNING_RATES, MAX_DEPTHS, MIN_CHILD_WEIGHTS = (0.05, 0.1, 0.2), (3, 4, 5, 6), (1, 5, 25)
        MODEL_PATH = MODEL_PATH.with_name(MODEL_PATH.stem + "_original.joblib")
    if args.test:
        evaluate_test()
    else:
        main()