
from pathlib import Path
import pandas as pd

# Directories
CACHE_DIR = Path("data/cache")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset splits
TRAIN_YEARS = [2021, 2022, 2023]
VALIDATION_YEARS = [2024]

# Columns used to construct the target
NUMERIC_COLUMNS = [
    "mailed_bldg",
    "mailed_land",
    "mailed_tot",
    "certified_tot",
]

# Model input features
FEATURE_COLUMNS = [
    "mailed_bldg",
    "mailed_land",
    "mailed_tot",
    "class",
    "township_code",
    "appeal_type",
]

# Identifiers retained for traceability, not used for training
IDENTIFIER_COLUMNS = [
    "pin",
    "case_no",
    "subkey",
    "row_id",
]


def load_year(year):
    path = CACHE_DIR / f"appeals_{year}.parquet"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the downloader for year {year} first."
        )

    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip()

    print(f"Loaded {year}: {len(df):,} rows")

    return df


def load_all_years(years):
    frames = [load_year(year) for year in years]
    return pd.concat(frames, ignore_index=True)


def preprocess(df):
    print("\nStarting preprocessing...")
    print(f"Original records: {len(df):,}")

    # 1. Keep only closed appeals
    if "status" not in df.columns:
        raise ValueError("Dataset is missing the status column.")

    df["status"] = (
        df["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    before = len(df)
    df = df[df["status"] == "closed"].copy()

    print(f"Non-closed records removed: {before - len(df):,}")

    # 2. Convert numerical columns
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["year"] = pd.to_numeric(
        df["year"], errors="coerce"
    )

    # 3. Remove invalid assessed values
    before = len(df)

    df = df.dropna(
        subset=["mailed_tot", "certified_tot", "year"]
    ).copy()

    df = df[
        (df["mailed_tot"] >= 0)
        & (df["certified_tot"] >= 0)
    ].copy()

    print(f"Invalid or missing outcome records removed: {before - len(df):,}")

    # 4. Remove duplicate records
    if "row_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["row_id"])
        print(f"Duplicate records removed: {before - len(df):,}")

    # 5. Create binary target
    # 1 = certified value is lower than mailed value
    # 0 = certified value is equal to or higher than mailed value
    df["target"] = (
        df["certified_tot"] < df["mailed_tot"]
    ).astype("int8")

    # 6. Clean categorical features
    for column in ["class", "township_code", "appeal_type"]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # 7. Convert year to string for consistent storage
    df["year"] = (
        df["year"]
        .astype("Int64")
        .astype("string")
    )

    # 8. Remove ALL rows with missing model features or target
    before = len(df)

    df = df.dropna(
        subset=FEATURE_COLUMNS + ["target"]
    ).copy()

    print(f"Rows removed due to missing features: {before - len(df):,}")

    # 9. Retain only required columns
    keep_columns = (
    FEATURE_COLUMNS
    + ["year", "target"]
    + IDENTIFIER_COLUMNS
)

    df = df[
        list(dict.fromkeys(
            column for column in keep_columns
            if column in df.columns
        ))
    ].copy()

    df = df[
        [column for column in keep_columns if column in df.columns]
    ].copy()

    # 10. Final missing-value verification
    missing_values = df[FEATURE_COLUMNS + ["target"]].isna().sum()

    if missing_values.sum() > 0:
        raise ValueError(
            f"Missing values remain:\n{missing_values}"
        )

    print(f"\nFinal usable records: {len(df):,}")

    print("\nTarget distribution:")
    print(df["target"].value_counts().sort_index())

    print("\nTarget proportions:")
    print(df["target"].value_counts(normalize=True).sort_index())

    print("\nMissing values in model features:")
    print(missing_values)

    return df


def main():
    # Load training data
    print("Loading training records...")
    train_raw = load_all_years(TRAIN_YEARS)

    # Load validation data
    print("\nLoading validation records...")
    validation_raw = load_all_years(VALIDATION_YEARS)

    # Preprocess both datasets
    train = preprocess(train_raw)
    validation = preprocess(validation_raw)

    # Save cleaned datasets
    train_path = OUTPUT_DIR / "train.csv"
    validation_path = OUTPUT_DIR / "validation.csv"

    train.to_csv(train_path, index=False)
    validation.to_csv(validation_path, index=False)

    print("\nPreprocessing complete.")
    print(f"Training records:   {len(train):,}")
    print(f"Validation records: {len(validation):,}")

    print(f"Saved: {train_path}")
    print(f"Saved: {validation_path}")

    print("\nTraining year distribution:")
    print(train["year"].value_counts().sort_index())

    print("\nValidation year distribution:")
    print(validation["year"].value_counts().sort_index())

    print("\nFinal verification:")
    print(
        "Training missing values:",
        train[FEATURE_COLUMNS + ["target"]].isna().sum().sum()
    )
    print(
        "Validation missing values:",
        validation[FEATURE_COLUMNS + ["target"]].isna().sum().sum()
    )


if __name__ == "__main__":
    main()
