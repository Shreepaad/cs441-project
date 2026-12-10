
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

CACHE_DIR = Path("data/cache")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_YEARS = [2021, 2022, 2023]
VALIDATION_YEARS = [2024]

NUMERIC_COLUMNS = [
    "mailed_bldg",
    "mailed_land",
    "mailed_tot",
    "certified_tot",
]

CATEGORICAL_COLUMNS = [
    "class",
    "township_code",
    "appeal_type",
    "year",
]

# Keep these for auditing, but never give them to the model.
IDENTIFIER_COLUMNS = [
    "pin",
    "case_no",
    "subkey",
    "row_id",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS[:3] + CATEGORICAL_COLUMNS


# --------------------------------------------------
# Load yearly Parquet files
# --------------------------------------------------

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


# --------------------------------------------------
# Clean data and construct target
# --------------------------------------------------

def preprocess(df):
    print("\nStarting preprocessing...")
    print(f"Original records: {len(df):,}")

    if "status" in df.columns:
        print("\nAppeal status distribution:")
        print(df["status"].value_counts(dropna=False).head(20))

    # Convert assessment values to numeric.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Convert year to a consistent string category.
    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce"
    )

    # Require usable mailed and certified total values.
    df = df.dropna(
        subset=["mailed_tot", "certified_tot", "year"]
    ).copy()

    # Exclude invalid negative assessment values.
    df = df[
        (df["mailed_tot"] >= 0)
        & (df["certified_tot"] >= 0)
    ].copy()

    # Remove duplicate source records using row_id.
    if "row_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["row_id"])
        print(f"Duplicate records removed: {before - len(df):,}")

    # Define the target using the actual assessment values.
    # Do NOT use the source 'change' column.
    df["target"] = (
        df["certified_tot"] < df["mailed_tot"]
    ).astype("int8")

    # Normalize categorical inputs.
    for column in ["class", "township_code", "appeal_type"]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    df["year"] = df["year"].astype("Int64").astype("string")

    # Keep only model inputs, target, and audit identifiers.
    keep_columns = (
        FEATURE_COLUMNS
        + ["target"]
        + IDENTIFIER_COLUMNS
    )

    df = df[
        [column for column in keep_columns if column in df.columns]
    ].copy()

    print(f"Usable records: {len(df):,}")
    print("\nTarget distribution:")
    print(df["target"].value_counts().sort_index())

    print("\nTarget proportions:")
    print(df["target"].value_counts(normalize=True).sort_index())

    return df


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("Loading training records...")
    train_raw = load_all_years(TRAIN_YEARS)

    print("\nLoading validation records...")
    validation_raw = load_all_years(VALIDATION_YEARS)

    train = preprocess(train_raw)
    validation = preprocess(validation_raw)

    train_path = OUTPUT_DIR / "train.csv"
    validation_path = OUTPUT_DIR / "validation.csv"

    train.to_csv(train_path, index=False)
    validation.to_csv(validation_path, index=False)

    print("\nPreprocessing complete.")
    print(f"Training records:   {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print(f"Saved: {train_path}")
    print(f"Saved: {validation_path}")

    print("\nYear distribution in training:")
    print(train["year"].value_counts().sort_index())

    print("\nYear distribution in validation:")
    print(validation["year"].value_counts().sort_index())


if __name__ == "__main__":
    main()
