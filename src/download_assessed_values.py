from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

URL = "https://datacatalog.cookcountyil.gov/resource/uzyt-m557.csv"
CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2020, 2026)
COLUMNS = "pin,year,nbhd,mailed_tot,certified_tot"


def download_year(year):
    parquet_path = CACHE_DIR / f"assessed_{year}.parquet"
    if parquet_path.exists():
        return f"{year}: already cached, skipping"

    csv_path = CACHE_DIR / f"assessed_{year}.csv"
    params = {
        "$select": COLUMNS,
        "$where": f"year={year}",
        "$limit": 5000000,  # more than one year's rows, so it all comes in one request
    }

    for attempt in range(3):
        try:
            with requests.get(URL, params=params, stream=True, timeout=600) as response:
                response.raise_for_status()
                with open(csv_path, "wb") as file:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        file.write(chunk)
            break
        except requests.RequestException as error:
            print(f"{year}: attempt {attempt + 1} failed ({error})", flush=True)
    else:
        return f"{year}: FAILED, rerun the script"

    df = pd.read_csv(csv_path, dtype={"pin": str, "nbhd": str})
    df.to_parquet(parquet_path, index=False)
    csv_path.unlink()
    return f"{year}: saved {len(df):,} rows"


if __name__ == "__main__":
    print("Downloading all years in parallel. This prints when each year finishes.", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for message in pool.map(download_year, YEARS):
            print(message, flush=True)