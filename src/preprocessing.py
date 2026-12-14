import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit

CACHE_DIR = Path("data/cache")
TEMPORAL_DIR = Path("data/processed")
RANDOM_DIR = Path("data/processed/random")

TRAIN_YEARS = [2021, 2022, 2023]
VALIDATION_YEARS = [2024]
TEST_YEARS = [2025]

RANDOM_POOL_YEARS = [2021, 2022, 2023, 2024]  # shuffled into train/validation in random mode
RANDOM_VALIDATION_FRACTION = 0.25
SEED = 0

SALE_LOOKBACK_YEARS = 5

NUMERIC_COLUMNS = ["mailed_bldg", "mailed_land", "mailed_tot", "certified_tot"]

FEATURE_COLUMNS = [
    "mailed_bldg",
    "mailed_land",
    "mailed_tot",
    "class",
    "township_code",
    "appeal_type",
]

IDENTIFIER_COLUMNS = ["pin", "case_no", "subkey", "row_id"]

SALE_FILTERS = [
    "is_multisale",
    "sale_filter_same_sale_within_365",
    "sale_filter_less_than_10k",
    "sale_filter_deed_type",
]

# Cook County reassesses one region per year
CITY_TOWNSHIPS = {70, 71, 72, 73, 74, 75, 76, 77}
NORTH_TOWNSHIPS = {10, 16, 17, 18, 20, 22, 23, 24, 25, 26, 29, 35, 38}
REASSESSMENT_YEARS = {
    "city": {2021, 2024},
    "north": {2022, 2025},
    "south": {2020, 2023},
}


def clean_pin(series):
    return (
        series.astype("string")
        .str.replace("-", "", regex=False)
        .str.strip()
        .str.zfill(14)
    )


def load_year(year):
    path = CACHE_DIR / f"appeals_{year}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the downloader for year {year} first.")
    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip()
    print(f"Loaded {year}: {len(df):,} rows")
    return df


def load_all_years(years):
    return pd.concat([load_year(year) for year in years], ignore_index=True)


def load_assessed(year):
    path = CACHE_DIR / f"assessed_{year}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run download_assessed_values.py first.")
    df = pd.read_parquet(path)
    df["pin"] = clean_pin(df["pin"])
    df["nbhd"] = df["nbhd"].astype("string").str.strip()
    df["mailed_tot"] = pd.to_numeric(df["mailed_tot"], errors="coerce")
    df["certified_tot"] = pd.to_numeric(df["certified_tot"], errors="coerce")
    return df.drop_duplicates(subset="pin")


def load_sales():
    path = CACHE_DIR / "sales.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run download_sales.py first.")
    df = pd.read_parquet(path)
    df["pin"] = clean_pin(df["pin"])

    # Keep only real market sales: no multi-parcel sales, duplicates, sales under $10k, or odd deeds
    for column in SALE_FILTERS:
        df[column] = df[column].astype("string").str.lower().eq("true")
    df = df[~df[SALE_FILTERS].any(axis=1)].copy()

    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
    df["sale_price"] = pd.to_numeric(df["sale_price"], errors="coerce")
    df = df.dropna(subset=["sale_date", "sale_price"])
    df = df[df["sale_price"] > 0]

    print(f"Usable market sales: {len(df):,}")
    return df[["pin", "sale_date", "sale_price"]]


def latest_sale_before(sales, year):
    # Most recent sale in the 5 years before Jan 1 of the tax year.
    # Sales on or after Jan 1 are never used, so nothing after the notice can leak in.
    cutoff = pd.Timestamp(year, 1, 1)
    earliest = pd.Timestamp(year - SALE_LOOKBACK_YEARS, 1, 1)

    recent = sales[(sales["sale_date"] < cutoff) & (sales["sale_date"] >= earliest)]
    latest = recent.sort_values("sale_date").drop_duplicates(subset="pin", keep="last").copy()
    latest["years_since_sale"] = (cutoff - latest["sale_date"]).dt.days / 365.25
    return latest[["pin", "sale_price", "years_since_sale"]]


def preprocess(df):
    print("\nStarting preprocessing...")
    print(f"Original records: {len(df):,}")

    df["status"] = df["status"].astype("string").str.strip().str.lower()
    before = len(df)
    df = df[df["status"] == "closed"].copy()
    print(f"Non-closed records removed: {before - len(df):,}")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["mailed_tot", "certified_tot", "year"])
    df = df[(df["mailed_tot"] >= 0) & (df["certified_tot"] >= 0)].copy()
    print(f"Invalid or missing outcome records removed: {before - len(df):,}")

    if "row_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["row_id"])
        print(f"Duplicate records removed: {before - len(df):,}")

    df["target"] = (df["certified_tot"] < df["mailed_tot"]).astype("int8")

    for column in ["class", "township_code", "appeal_type"]:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)

    df["year"] = df["year"].astype("Int64").astype("string")

    before = len(df)
    df = df.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
    print(f"Rows removed due to missing features: {before - len(df):,}")

    keep_columns = FEATURE_COLUMNS + ["year", "target"] + IDENTIFIER_COLUMNS
    df = df[[c for c in keep_columns if c in df.columns]].copy()

    print(f"Final usable records: {len(df):,}")
    return df


def add_value_history(df):
    df = df.copy()
    df["pin"] = clean_pin(df["pin"])
    sales = load_sales()

    parts = []
    for year, rows in df.groupby("year"):
        year = int(year)

        current = load_assessed(year)[["pin", "nbhd", "mailed_tot"]]
        previous = load_assessed(year - 1)[["pin", "mailed_tot", "certified_tot"]].rename(
            columns={"mailed_tot": "prev_mailed_tot", "certified_tot": "prev_certified_tot"}
        )
        latest = latest_sale_before(sales, year)

        # Neighborhood stats use every property, but only values known when notices are mailed:
        # this year's mailed value, last year's final values, and sales before Jan 1.
        everyone = current.merge(previous, on="pin", how="left").merge(latest, on="pin", how="left")
        everyone["change"] = (
            everyone["mailed_tot"] / everyone["prev_certified_tot"] - 1
        ).where(everyone["prev_certified_tot"] > 0)
        everyone["prev_change"] = (
            everyone["prev_certified_tot"] / everyone["prev_mailed_tot"] - 1
        ).where(everyone["prev_mailed_tot"] > 0)
        everyone["sale_ratio"] = everyone["mailed_tot"] / everyone["sale_price"]

        nbhd_stats = everyone.groupby("nbhd").agg(
            nbhd_median_change=("change", "median"),
            nbhd_prev_change=("prev_change", "median"),
            nbhd_sale_ratio=("sale_ratio", "median"),
        )

        rows = rows.merge(current[["pin", "nbhd"]], on="pin", how="left")
        rows = rows.merge(previous, on="pin", how="left")
        rows = rows.merge(latest, on="pin", how="left")
        rows = rows.merge(nbhd_stats, left_on="nbhd", right_index=True, how="left")

        matched = rows["prev_certified_tot"].notna().mean()
        with_sale = rows["sale_price"].notna().mean()
        print(f"{year}: {matched:.1%} matched to last year's value, {with_sale:.1%} have a recent sale")
        parts.append(rows)

    df = pd.concat(parts, ignore_index=True)

    prev_certified = df["prev_certified_tot"]
    prev_mailed = df["prev_mailed_tot"]

    df["has_prior"] = prev_certified.notna().astype("int8")
    df["pct_change"] = (df["mailed_tot"] / prev_certified - 1).where(prev_certified > 0)
    df["relative_change"] = df["pct_change"] - df["nbhd_median_change"]

    # How much more this property was cut last year than its neighborhood.
    # Countywide events like the 2020 adjustment hit the whole neighborhood, so they cancel out.
    prev_change = (prev_certified / prev_mailed - 1).where(prev_mailed > 0)
    df["prev_relative_reduction"] = prev_change - df["nbhd_prev_change"]

    # Assessed value compared with what the property actually sold for,
    # relative to the same ratio for its neighbors (removes assessment-level differences)
    df["has_recent_sale"] = df["sale_price"].notna().astype("int8")
    df["sale_ratio"] = df["mailed_tot"] / df["sale_price"]
    df["relative_sale_ratio"] = df["sale_ratio"] / df["nbhd_sale_ratio"]
    df["years_since_sale"] = df["years_since_sale"].fillna(-1)

    fill_columns = [
        "pct_change",
        "nbhd_median_change",
        "relative_change",
        "prev_relative_reduction",
        "sale_ratio",
        "relative_sale_ratio",
    ]
    for column in fill_columns:
        df[column] = df[column].replace([np.inf, -np.inf], np.nan).fillna(-999)

    township = pd.to_numeric(df["township_code"], errors="coerce")
    region = np.where(
        township.isin(CITY_TOWNSHIPS), "city",
        np.where(township.isin(NORTH_TOWNSHIPS), "north", "south"),
    )
    df["reassessment_year"] = [
        int(year in REASSESSMENT_YEARS[r]) for r, year in zip(region, df["year"].astype(int))
    ]

    return df.drop(columns=[
        "nbhd",
        "prev_mailed_tot",
        "prev_certified_tot",
        "nbhd_prev_change",
        "sale_price",
        "nbhd_sale_ratio",
    ])


def link_groups(df):
    # Parcels that share an appeal case are linked, so a property (and everything
    # appealed alongside it) always lands entirely in train or entirely in validation
    pins = df["pin"].astype("category").cat.codes.to_numpy()
    case_key = df["year"] + "|" + df["case_no"].astype("string").fillna(df["pin"])
    cases = case_key.astype("category").cat.codes.to_numpy()

    size = pins.max() + 1 + cases.max() + 1
    graph = coo_matrix(
        (np.ones(len(df)), (pins, pins.max() + 1 + cases)),
        shape=(size, size),
    )
    _, labels = connected_components(graph, directed=False)
    return labels[pins]


def random_group_split(df):
    df = df.reset_index(drop=True).copy()
    df["group"] = link_groups(df)

    largest = df["group"].value_counts().iloc[0]
    print(f"\nLinked groups: {df['group'].nunique():,} (largest has {largest:,} rows)")

    splitter = GroupShuffleSplit(n_splits=1, test_size=RANDOM_VALIDATION_FRACTION, random_state=SEED)
    train_index, validation_index = next(splitter.split(df, groups=df["group"]))

    df = df.drop(columns="group")
    return df.iloc[train_index], df.iloc[validation_index]


def save_split(part, output_dir, name, total_rows):
    path = output_dir / f"{name}.csv"
    part.to_csv(path, index=False)
    print(f"\n{name}: {len(part):,} rows ({len(part) / total_rows:.1%}), positive rate {part['target'].mean():.3f}")
    print(f"  years: {sorted(part['year'].astype(int).unique().tolist())}")
    print(f"  has last year's value: {part['has_prior'].mean():.1%}")
    print(f"  has a recent sale:     {part['has_recent_sale'].mean():.1%}")
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["temporal", "random"],
        default="temporal",
        help="temporal: 2021-23 / 2024 / 2025. random: grouped random 75/25 of 2021-24, 2025 test.",
    )
    split_mode = parser.parse_args().split

    years = TRAIN_YEARS + VALIDATION_YEARS + TEST_YEARS
    df = add_value_history(preprocess(load_all_years(years)))
    year_int = df["year"].astype(int)

    # 2025 is always the untouched test set, in both modes
    test = df[year_int.isin(TEST_YEARS)]

    if split_mode == "temporal":
        output_dir = TEMPORAL_DIR
        train = df[year_int.isin(TRAIN_YEARS)]
        validation = df[year_int.isin(VALIDATION_YEARS)]
    else:
        output_dir = RANDOM_DIR
        pool = df[year_int.isin(RANDOM_POOL_YEARS)]
        train, validation = random_group_split(pool)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSplit mode: {split_mode}")

    total_rows = len(train) + len(validation) + len(test)
    for name, part in [("train", train), ("validation", validation), ("test", test)]:
        save_split(part, output_dir, name, total_rows)


if __name__ == "__main__":
    main()