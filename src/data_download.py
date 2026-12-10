
import argparse
import shutil
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.exceptions import RequestException


API_URL = "https://datacatalog.cookcountyil.gov/resource/y282-6ig3.json"

CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "pin", "year", "class", "township_code", "case_no",
    "hearing_type", "subkey", "appeal_type", "status",
    "mailed_bldg", "mailed_land", "mailed_tot",
    "certified_bldg", "certified_land", "certified_tot",
    "change", "reason_code1", "reason_desc1",
    "agent_code", "agent_name", "row_id",
    "reason_code2", "reason_code3",
]

BATCH_SIZE = 10_000
MAX_RETRIES = 5
TIMEOUT = (20, 180)


def fetch_batch(session, year, offset):
    params = {
        "$select": ",".join(COLUMNS),
        "$where": f"year = {year}",
        "$limit": BATCH_SIZE,
        "$offset": offset,
        "$order": "row_id ASC",
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=TIMEOUT,
            )
            response.raise_for_status()
            return response.json()

        except (RequestException, ValueError) as error:
            if attempt == MAX_RETRIES - 1:
                raise

            wait = 2 ** attempt
            print(
                f"Year {year}: request failed: {error}\n"
                f"Retrying in {wait} seconds...",
                flush=True,
            )
            time.sleep(wait)


def get_cached_rows(parts_dir):
    """Count records already saved in batch files."""

    total = 0

    for part in sorted(parts_dir.glob("part_*.parquet")):
        total += pq.ParquetFile(part).metadata.num_rows

    return total


def download_year(session, year, force=False):
    output_file = CACHE_DIR / f"appeals_{year}.parquet"
    parts_dir = CACHE_DIR / f"appeals_{year}_parts"

    if output_file.exists() and not force:
        print(f"{year}: cached file already exists. Skipping.")
        return

    if force and parts_dir.exists():
        shutil.rmtree(parts_dir)

    parts_dir.mkdir(parents=True, exist_ok=True)

    offset = get_cached_rows(parts_dir)

    print(f"\nDownloading {year}. Already cached: {offset:,} records.")

    while True:
        batch = fetch_batch(session, year, offset)

        if not batch:
            break

        df = pd.DataFrame(batch)
        df.columns = df.columns.str.strip()

        if "year" not in df.columns:
            raise ValueError(f"Year column missing in {year} response.")

        returned_years = pd.to_numeric(
            df["year"], errors="coerce"
        ).dropna().unique()

        if len(returned_years) != 1 or returned_years[0] != year:
            raise ValueError(f"Unexpected year returned for {year}.")

        # Normalize types across batches. Numeric conversion happens
        # later during preprocessing.
        df = df.reindex(columns=COLUMNS).astype("string")

        table = pa.Table.from_pandas(df, preserve_index=False)

        part_file = parts_dir / f"part_{offset:012d}.parquet"
        temp_file = parts_dir / f"part_{offset:012d}.tmp.parquet"

        pq.write_table(
            table,
            temp_file,
            compression="snappy",
        )
        temp_file.replace(part_file)

        received = len(df)
        offset += received

        print(f"{year}: retrieved {offset:,} records", flush=True)

        time.sleep(0.3)

    if offset == 0:
        print(f"{year}: no records returned.")
        return

    # Combine the saved batches into one yearly Parquet file.
    temp_output = CACHE_DIR / f"appeals_{year}.tmp.parquet"
    writer = None

    try:
        for part in sorted(parts_dir.glob("part_*.parquet")):
            table = pq.read_table(part)

            if writer is None:
                writer = pq.ParquetWriter(
                    temp_output,
                    table.schema,
                    compression="snappy",
                )

            writer.write_table(table)

    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise RuntimeError(f"No Parquet batches found for {year}.")

    temp_output.replace(output_file)
    shutil.rmtree(parts_dir)

    print(
        f"Completed {year}: {offset:,} records saved to {output_file}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download Cook County appeal records by year."
    )

    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=[2021, 2022, 2023],
        help="Years to retrieve. Defaults to 2021 2022 2023.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload years even if cached files exist.",
    )

    args = parser.parse_args()

    valid_years = {2021, 2022, 2023, 2024, 2025}

    if not set(args.years).issubset(valid_years):
        parser.error("Supported years are 2021 through 2025.")

    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "AppealAssist-CS441-Project"
        })

        for year in args.years:
            download_year(session, year, args.force)

    print("\nRequested downloads completed.", flush=True)


if __name__ == "__main__":
    main()
