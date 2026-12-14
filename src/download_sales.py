from pathlib import Path

import pandas as pd
import requests

URL = "https://datacatalog.cookcountyil.gov/resource/wvhk-k5uv.csv"
CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = (
    "pin,sale_date,sale_price,is_multisale,"
    "sale_filter_same_sale_within_365,sale_filter_less_than_10k,sale_filter_deed_type"
)


def main():
    parquet_path = CACHE_DIR / "sales.parquet"
    if parquet_path.exists():
        print("Sales already cached, skipping")
        return

    csv_path = CACHE_DIR / "sales.csv"
    params = {
        "$select": COLUMNS,
        "$where": "year >= 2015",  # 2021 rows look back 5 years, to 2016
        "$limit": 5000000,
    }

    print("Downloading sales (one request, prints when done)...", flush=True)
    with requests.get(URL, params=params, stream=True, timeout=900) as response:
        response.raise_for_status()
        with open(csv_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)

    df = pd.read_csv(csv_path, dtype={"pin": str})
    df.to_parquet(parquet_path, index=False)
    csv_path.unlink()
    print(f"Saved {len(df):,} sales to {parquet_path}")


if __name__ == "__main__":
    main()