"""Places the counter data next to the Strava trips on the same spot.

Usage:
    uv run python scripts/datasets/merge_counters_strava.py

Writes one table for all counters, the same data per counter, the range of
each counter and the years to leave out.
"""

import json
import logging
import pickle

import numpy as np
import pandas as pd

from src import aux_utilities
from src import config
from src import loading_datasets


def merge_counter(
    counter: pd.Series, strava_trips: pd.DataFrame, weather: pd.DataFrame
) -> pd.DataFrame:
    """Builds the daily table of one counter.

    Args:
        counter: Row of the counter table.
        strava_trips: Trips per segment and day.
        weather: Weather per day.

    Returns:
        One row per weekday with a valid count.
    """
    days = aux_utilities.combine_counter_and_strava(counter, strava_trips)
    days = aux_utilities.keep_weekdays(
        days.merge(weather, on="date", how="left")
    )
    days = aux_utilities.drop_missing_counts(days)
    days["year"] = days["date"].dt.year
    days["month"] = days["date"].dt.month
    for source in ("strava", "counter"):
        trips = days[f"{source}_trips"]
        days[f"{source}_trips_normalised"] = aux_utilities.scale_to_range(trips)
    for source in ("counter", "strava"):
        days[f"{source}_trips_log"] = np.log1p(days[f"{source}_trips"])
    return days


def ranges(
    merged: dict[str, pd.DataFrame], column: str
) -> dict[int, dict[str, float]]:
    """Returns the lowest and highest value for each counter id."""
    return {
        int(days["identifier_counter_int"].iloc[0]): {
            "max": float(days[column].max()),
            "min": float(days[column].min()),
        }
        for days in merged.values()
    }


def main() -> None:
    """Merges all counters and writes the tables."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    counters = loading_datasets.loading_bike_counters()
    weather = pd.read_csv(config.WEATHER_FILE, parse_dates=["date"])
    matched = {
        edge
        for _, counter in counters.iterrows()
        for edge in aux_utilities.matched_edges(counter)
    }
    strava_trips = pd.read_parquet(
        config.STRAVA_TOTAL_FILE, filters=[("edge_uid", "in", matched)]
    )

    merged = {
        counter["device_name"]: merge_counter(counter, strava_trips, weather)
        for _, counter in counters.iterrows()
    }
    combined = pd.concat(merged.values(), ignore_index=True)
    excluded = aux_utilities.years_to_exclude(combined)
    logging.info("%d days, left out later: %s", len(combined), excluded)

    aux_utilities.add_calendar_features(combined).to_csv(
        config.MERGED_FILE, index=False
    )
    with open(config.MERGED_PER_COUNTER_FILE, "wb") as file:
        pickle.dump(merged, file)
    with open(config.EXCLUDED_YEARS_FILE, "wb") as file:
        pickle.dump(excluded, file)
    for path, column in (
        (config.COUNTER_RANGES_FILE, "counter_trips"),
        (config.STRAVA_RANGES_FILE, "strava_trips"),
    ):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(ranges(merged, column), file)


if __name__ == "__main__":
    main()
