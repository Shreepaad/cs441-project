import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROCESSED_DIR = Path("data/processed")
MODEL_PATH = Path("models/logistic_regression.joblib")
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
NUMERIC_FEATURES = [
    "mailed_bldg",
    "mailed_land",
    "mailed_tot",
    *HISTORY_AND_SALES_FEATURES,
]
CATEGORICAL_FEATURES = ["class", "township_code", "appeal_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
C_VALUES = (1.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 10.0, 100.0)


def use_original_features():
    # Train on only the original 6 features, from before history and sales were added.
    global HISTORY_AND_SALES_FEATURES, NUMERIC_FEATURES, FEATURES
    HISTORY_AND_SALES_FEATURES = []
    NUMERIC_FEATURES = ["mailed_bldg", "mailed_land", "mailed_tot"]
    FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_split(name, processed_dir=PROCESSED_DIR):
    path = processed_dir / f"{name}.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run src/preprocessing.py first.")

    data = pd.read_csv(
        path,
        usecols=FEATURES + ["target"],
        dtype={column: str for column in CATEGORICAL_FEATURES},
    )
    complete = data.dropna().copy()
    for column in HISTORY_AND_SALES_FEATURES:
        complete[column] = complete[column].replace(-999, 0).clip(-5, 5)
    if set(complete["target"].unique()) != {0, 1}:
        raise SystemExit(f"{path} must contain both binary target classes.")
    return complete[FEATURES], complete["target"]


def main(processed_dir=PROCESSED_DIR, model_path=MODEL_PATH):
    train_features, train_target = load_split("train", processed_dir)
    validation_features, validation_target = load_split("validation", processed_dir)

    transform = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    train_encoded = transform.fit_transform(train_features)
    validation_encoded = transform.transform(validation_features)

    best_ap = -1.0
    for c in C_VALUES:
        candidate = LogisticRegression(C=c, max_iter=500)
        candidate.fit(train_encoded, train_target)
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

    print(f"Selected C: {best_classifier.C:g}")
    print(f"Validation average precision: {best_ap:.6f}")
    print(f"Validation cutoff: {threshold:.4f}")
    print(f"Training error: {(train_predictions != train_target).mean():.2%}")
    print(f"Validation error: {(predictions != validation_target).mean():.2%}")
    print(f"Precision: {precision_score(validation_target, predictions):.4f}")
    print(f"Recall: {recall_score(validation_target, predictions):.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold}, model_path)
    print(f"Saved {model_path}")


def evaluate_test(processed_dir=PROCESSED_DIR, model_path=MODEL_PATH):
    if not model_path.is_file():
        raise SystemExit(f"Missing {model_path}. Run this script without --test first.")

    bundle = joblib.load(model_path)
    model = bundle["pipeline"]
    threshold = bundle["threshold"]
    if list(model.feature_names_in_) != FEATURES:
        raise SystemExit(f"{model_path} uses older features. Retrain without --test first.")

    test_features, target = load_split("test", processed_dir)
    probabilities = model.predict_proba(test_features)[:, 1]
    predictions = probabilities >= threshold

    print(f"Test C: {model.named_steps['classifier'].C:g}")
    print(f"Saved cutoff: {threshold:.4f}")
    print(f"Test error: {(predictions != target).mean():.2%}")
    print(f"Test average precision: {average_precision_score(target, probabilities):.4f}")
    print(f"Precision: {precision_score(target, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(target, predictions, zero_division=0):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate AppealAssist logistic regression.")
    parser.add_argument("--test", action="store_true", help="Evaluate the saved model on 2025.")
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--original", action="store_true", help="Use only the original 6 features.")
    args = parser.parse_args()
    processed_dir, model_path = PROCESSED_DIR, MODEL_PATH
    if args.split == "random":
        processed_dir = PROCESSED_DIR / "random"
        model_path = Path("models/logistic_regression_random.joblib")
    if args.original:
        use_original_features()
        model_path = model_path.with_name(model_path.stem + "_original.joblib")
    if args.test:
        evaluate_test(processed_dir, model_path)
    else:
        main(processed_dir, model_path)
