from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit

from preprocessing import load_all_years, preprocess

# Random 60/20/20 split of 2021-2025. Parcels and shared appeal cases stay in one split.
OUTPUT_DIR = Path("data/processed/random")
YEARS = [2021, 2022, 2023, 2024, 2025]
SEED = 0


def link_groups(df):
    pins = df["pin"].astype("category").cat.codes.to_numpy()
    cases = (df["year"] + "|" + df["case_no"].fillna(df["pin"])).astype("category").cat.codes.to_numpy()
    size = pins.max() + 1 + cases.max() + 1
    graph = coo_matrix((np.ones(len(df)), (pins, pins.max() + 1 + cases)), shape=(size, size))
    _, labels = connected_components(graph, directed=False)
    return labels[pins]


def split_by_group(df, fraction):
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=SEED)
    keep, held_out = next(splitter.split(df, groups=df["group"]))
    return df.iloc[keep], df.iloc[held_out]


def main():
    data = preprocess(load_all_years(YEARS)).reset_index(drop=True)
    data["group"] = link_groups(data)

    rest, test = split_by_group(data, 0.2)
    train, validation = split_by_group(rest, 0.25)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("validation", validation), ("test", test)]:
        path = OUTPUT_DIR / f"{name}.csv"
        split.drop(columns="group").to_csv(path, index=False)
        print(f"{name}: {len(split):,} rows, reduction rate {split['target'].mean():.4f}, saved {path}")


if __name__ == "__main__":
    main()
