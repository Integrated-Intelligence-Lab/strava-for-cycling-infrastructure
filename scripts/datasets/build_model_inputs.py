"""Adds the model features to the daily trips of all Strava segments.

Usage:
    uv run python scripts/datasets/build_model_inputs.py

Writes one file per year.
"""

import json
import logging

import pandas as pd

from src import aux_utilities
from src import config


def normalise_trips(trips: pd.Series, region_index: pd.Series) -> pd.Series:
    """Scales trips by the range of the counter in the same region.

    Args:
        trips: Trips per segment and day.
        region_index: Position of the region for each row, starting at 0.

    Returns:
        The trips, where 0 and 1 are the quietest and busiest day at the
        counter. Busy segments can exceed 1.
    """
    with open(config.STRAVA_RANGES_FILE, encoding="utf-8") as file:
        ranges = pd.DataFrame(json.load(file)).T
    ranges.index = ranges.index.astype(int) - 1
    low = region_index.map(ranges["min"])
    high = region_index.map(ranges["max"])
    return (trips - low) / (high - low)


def daily_features(dates: pd.Series) -> pd.DataFrame:
    """Builds the calendar and weather features, one row per day."""
    days = pd.DataFrame({"date": dates.drop_duplicates()})
    weather = pd.read_csv(config.WEATHER_FILE, parse_dates=["date"])
    days = days.merge(weather, on="date", how="left")
    days = aux_utilities.keep_weekdays(days)
    days = days.assign(year=days["date"].dt.year, month=days["date"].dt.month)
    return aux_utilities.add_calendar_features(days)[
        [
            "date",
            "year",
            *config.CALENDAR_FEATURES,
            *config.WEATHER_FEATURES,
        ]
    ]


def main() -> None:
    """Builds the inputs and writes one file per year."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    trips = pd.read_parquet(config.STRAVA_TOTAL_FILE)
    features = daily_features(trips["date"])
    regions = pd.read_parquet(config.EDGE_REGIONS_FILE).set_index("edge_uid")
    for year, days in features.groupby("year"):
        # Only weekdays are left in the features.
        in_year = trips[trips["date"].isin(days["date"])]
        in_year = in_year.assign(
            counter_region_index=in_year["edge_uid"].map(
                regions["counter_region_index"]
            )
        ).dropna(subset=["counter_region_index"])
        in_year = in_year.astype({"counter_region_index": "int64"})
        in_year[config.STRAVA_FEATURE] = normalise_trips(
            in_year["strava_trips"], in_year["counter_region_index"]
        )
        in_year = in_year.merge(days.drop(columns="year"), on="date")
        in_year.to_parquet(config.enhanced_strava_file(year), index=False)
        logging.info("%d: %d rows", year, len(in_year))


if __name__ == "__main__":
    main()
