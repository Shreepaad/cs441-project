import argparse
from pathlib import Path

if __package__:
    from .logistic_regression import evaluate_test, main, use_original_features
else:
    from logistic_regression import evaluate_test, main, use_original_features


PROCESSED_DIR = Path("data/processed/random")
MODEL_PATH = Path("models/logistic_regression_random.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run logistic regression with the grouped random split.")
    parser.add_argument("--test", action="store_true", help="Evaluate the saved model on 2025.")
    parser.add_argument("--original", action="store_true", help="Use only the original 6 features.")
    args = parser.parse_args()
    if args.original:
        use_original_features()
        MODEL_PATH = Path("models/logistic_regression_random_original.joblib")
    if args.test:
        evaluate_test(PROCESSED_DIR, MODEL_PATH)
    else:
        main(PROCESSED_DIR, MODEL_PATH)
