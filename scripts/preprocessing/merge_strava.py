"""Merges the quarterly Strava Metro files into one table with daily trips.

Usage:
    uv run python scripts/preprocessing/merge_strava.py
"""

import concurrent.futures
import logging

import pandas as pd

from src import config

# The study runs until 30 September 2024.
LAST_QUARTER = {year: 4 for year in config.YEARS} | {2024: 3}


def read_quarter(year: int, quarter: int) -> pd.DataFrame:
    """Reads one file and sums the activity types per segment and day."""
    folder = config.STRAVA_DIR / str(year)
    rides = pd.read_csv(
        folder / f"strava_edges_{year}_s{quarter}.csv",
        usecols=["edge_uid", "date", "total_trip_count"],
        engine="pyarrow",
    )
    rides["date"] = pd.to_datetime(rides["date"])
    return rides.groupby(["edge_uid", "date"], as_index=False)[
        "total_trip_count"
    ].sum()


def merge_quarters() -> pd.DataFrame:
    """Merges all quarters, sorted by date and segment."""
    quarters = [
        (year, quarter)
        for year, last in LAST_QUARTER.items()
        for quarter in range(1, last + 1)
    ]
    # A few files at a time, to limit memory use.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        tables = list(
            executor.map(lambda quarter: read_quarter(*quarter), quarters)
        )
    merged = pd.concat(tables, ignore_index=True)
    merged = merged.rename(columns={"total_trip_count": "strava_trips"})
    # A day can be split over two files.
    if merged.duplicated(["edge_uid", "date"]).any():
        merged = merged.groupby(["edge_uid", "date"], as_index=False).sum()
    return merged.sort_values(["date", "edge_uid"], ignore_index=True)


def main() -> None:
    """Merges the files and writes the table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    merged = merge_quarters()
    merged.to_parquet(config.STRAVA_TOTAL_FILE, index=False)
    logging.info("%d rows in %s", len(merged), config.STRAVA_TOTAL_FILE)


if __name__ == "__main__":
    main()
