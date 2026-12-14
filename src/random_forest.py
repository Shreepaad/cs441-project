import argparse
import shutil
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Set by set_split() at startup
PROCESSED_DIR = Path("data/processed")
MODEL_PATH = Path("models/random_forest.joblib")
BACKUP_PATH = Path("models/random_forest_previous.joblib")

BASE_NUMERIC = [
    "mailed_bldg",
    "mailed_land",
    "mailed_tot",
]

CATEGORICAL_FEATURES = [
    "class",
    "township_code",
    "appeal_type",
]

HISTORY = [
    "pct_change",
    "nbhd_median_change",
    "relative_change",
    "prev_relative_reduction",
    "has_prior",
    "reassessment_year",
]

SALES = [
    "has_recent_sale",
    "years_since_sale",
    "sale_ratio",
    "relative_sale_ratio",
]

VARIANT_FEATURES = {
    "history": HISTORY,
    "history_sales": HISTORY + SALES,
}

ALL_FEATURES = BASE_NUMERIC + HISTORY + SALES + CATEGORICAL_FEATURES

VARIANTS = tuple(VARIANT_FEATURES)
MAX_DEPTHS = (25, None)
MIN_SAMPLES_LEAF = (20, 50)
N_ESTIMATORS = 200

CHECK_BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]


def set_split(mode):
    global PROCESSED_DIR, MODEL_PATH, BACKUP_PATH
    if mode == "random":
        PROCESSED_DIR = Path("data/processed/random")
        MODEL_PATH = Path("models/random_forest_random.joblib")
        BACKUP_PATH = Path("models/random_forest_random_previous.joblib")
    else:
        PROCESSED_DIR = Path("data/processed")
        MODEL_PATH = Path("models/random_forest.joblib")
        BACKUP_PATH = Path("models/random_forest_previous.joblib")
    print(f"Split mode: {mode}  (data: {PROCESSED_DIR}, model: {MODEL_PATH})")


def load_split(name):
    path = PROCESSED_DIR / f"{name}.csv"

    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run preprocessing.py with the matching --split first.")

    data = pd.read_csv(
        path,
        usecols=ALL_FEATURES + ["target"],
        dtype={column: str for column in CATEGORICAL_FEATURES},
    )

    if data.isna().any().any():
        raise SystemExit(f"{path} contains missing values.")

    if set(data["target"].unique()) != {0, 1}:
        raise SystemExit(f"{path} must contain both target classes.")

    return data[ALL_FEATURES], data["target"]


def get_numeric_features(variant):
    return BASE_NUMERIC + VARIANT_FEATURES[variant]


def select_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    precision = precision[:-1]
    recall = recall[:-1]

    denominator = 0.25 * precision + recall
    scores = np.divide(
        1.25 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    return float(thresholds[np.argmax(scores)])


def build_model(variant, depth, leaf):
    transform = ColumnTransformer([
        ("numeric", "passthrough", get_numeric_features(variant)),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])

    # No class weighting: every appeal counts equally
    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=depth,
        min_samples_leaf=leaf,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("features", transform),
        ("classifier", classifier),
    ])


def print_results(label, y_true, probabilities, threshold):
    predictions = probabilities >= threshold
    print(f"{label} AP: {average_precision_score(y_true, probabilities):.6f}")
    print(f"{label} positive rate: {y_true.mean():.4f}")
    print(f"{label} error: {(predictions != y_true).mean():.2%}")
    print(f"Precision: {precision_score(y_true, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, predictions, zero_division=0):.4f}")


def print_tradeoff(y_true, probabilities):
    print("\nPRECISION / RECALL TRADEOFF (validation)")
    print("Threshold  Flagged  Precision  Recall")
    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        predictions = probabilities >= threshold
        if predictions.sum() == 0:
            continue
        print(
            f"{threshold:>9.2f}  {predictions.mean():>6.1%}  "
            f"{precision_score(y_true, predictions):>9.3f}  "
            f"{recall_score(y_true, predictions):>6.3f}"
        )


def print_chance_check(label, y_true, probabilities):
    # For each score range: how often did those appeals actually win?
    y_true = np.asarray(y_true)
    bucket = pd.cut(probabilities, CHECK_BINS, include_lowest=True)
    table = (
        pd.DataFrame({"predicted": probabilities, "actual": y_true})
        .groupby(bucket, observed=True)
        .agg(
            appeals=("actual", "size"),
            avg_predicted=("predicted", "mean"),
            actual_win_rate=("actual", "mean"),
        )
        .round(3)
    )
    print(f"\n{label}  (Brier score: {brier_score_loss(y_true, probabilities):.4f})")
    print(table.to_string())


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    print(f"Training records: {len(X_train):,}")
    print(f"Validation records: {len(X_val):,}")

    configurations = list(product(VARIANTS, MAX_DEPTHS, MIN_SAMPLES_LEAF))
    print(f"\nTesting {len(configurations)} configurations...")

    best_ap = -1.0
    best_model = None
    best_params = None
    best_probabilities = None
    best_by_variant = {}

    for variant, depth, leaf in configurations:
        print(f"\nVariant={variant}, depth={depth}, leaf={leaf}", flush=True)

        candidate = build_model(variant, depth, leaf)
        candidate.fit(X_train, y_train)

        probabilities = candidate.predict_proba(X_val)[:, 1]
        ap = average_precision_score(y_val, probabilities)
        print(f"Validation AP: {ap:.6f}", flush=True)

        best_by_variant[variant] = max(best_by_variant.get(variant, -1.0), ap)

        if ap > best_ap:
            best_ap = ap
            best_model = candidate
            best_probabilities = probabilities
            best_params = {
                "feature_variant": variant,
                "n_estimators": N_ESTIMATORS,
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "max_features": "sqrt",
                "class_weight": None,
            }

    threshold = select_threshold(y_val, best_probabilities)

    print("\nBEST AP PER VARIANT")
    print("-------------------")
    for variant, ap in best_by_variant.items():
        print(f"{variant}: {ap:.6f}")

    print("\nBEST RANDOM FOREST")
    print("------------------")
    print(best_params)
    print(f"Threshold (F0.5): {threshold:.4f}")

    train_probabilities = best_model.predict_proba(X_train)[:, 1]
    print_results("Training", y_train, train_probabilities, threshold)
    print()
    print_results("Validation", y_val, best_probabilities, threshold)

    print_tradeoff(y_val, best_probabilities)
    print_chance_check("CHANCE CHECK (validation)", y_val, best_probabilities)

    importances = best_model.named_steps["classifier"].feature_importances_
    names = best_model.named_steps["features"].get_feature_names_out()
    top = pd.Series(importances, index=names).sort_values(ascending=False).head(12)
    print("\nTop 12 features:")
    print(top.to_string())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        shutil.copy2(MODEL_PATH, BACKUP_PATH)
        print(f"\nPrevious model backed up to {BACKUP_PATH}")

    joblib.dump(
        {
            "pipeline": best_model,
            "threshold": threshold,
            "parameters": best_params,
            "feature_variant": best_params["feature_variant"],
        },
        MODEL_PATH,
    )
    print(f"Saved: {MODEL_PATH}")


def evaluate_test():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing {MODEL_PATH}. Train the model first.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["pipeline"]
    threshold = bundle["threshold"]

    X_test, y_test = load_split("test")
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n2025 TEST RESULTS")
    print("-----------------")
    print(f"Parameters: {bundle['parameters']}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Records: {len(X_test):,}")
    print_results("Test", y_test, probabilities, threshold)
    print_chance_check("CHANCE CHECK (2025 test)", y_test, probabilities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--original", action="store_true", help="Use only the original 6 features.")
    args = parser.parse_args()

    set_split(args.split)
    if args.original:
        VARIANT_FEATURES["original"] = []
        VARIANTS = ("original",)
        MODEL_PATH = MODEL_PATH.with_name(MODEL_PATH.stem + "_original.joblib")
        BACKUP_PATH = BACKUP_PATH.with_name(BACKUP_PATH.stem + "_original.joblib")

    if args.test:
        evaluate_test()
    else:
        main()