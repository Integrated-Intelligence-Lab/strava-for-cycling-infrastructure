"""Prepares counter, Strava and weather tables for the model."""

import json

import holidays
import numpy as np
import pandas as pd

from src import config

SATURDAY = 6
WORKDAYS_PER_WEEK = 5
MONTHS_PER_YEAR = 12


def matched_edges(counter: pd.Series) -> list[int]:
    """Lists the Strava segments that represent the location of a counter."""
    columns = ["edgeUID checked", "Parallel edgeUID", "2nd Parallel edgeUID"]
    return counter[columns].dropna().astype("int64").tolist()


def load_counter_history(device_name: str) -> pd.DataFrame:
    """Loads the counts of one counter, summed from 15 minutes to a day."""
    path = config.COUNTERS_DIR / "raw" / f"{device_name}_history.csv"
    history = pd.read_csv(path, usecols=["Date", "Count"])
    daily = history.groupby("Date", as_index=False)["Count"].sum()
    daily = daily.rename(columns={"Date": "date", "Count": "counter_trips"})
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def combine_counter_and_strava(
    counter: pd.Series, strava_trips: pd.DataFrame
) -> pd.DataFrame:
    """Places the counts of a counter next to the Strava trips on its spot.

    Args:
        counter: Row of the counter table.
        strava_trips: Trips per segment and day (`edge_uid`, `date` and
            `strava_trips`), at least for the segments of this counter.

    Returns:
        One row per day in the history of the counter.
    """
    daily = load_counter_history(counter["device_name"])
    daily["identifier_counter"] = counter["device_name"]
    daily["identifier_counter_int"] = int(counter["id"])
    on_spot = strava_trips["edge_uid"].isin(matched_edges(counter))
    trips = strava_trips[on_spot].groupby("date", as_index=False)
    return daily.merge(trips["strava_trips"].sum(), on="date", how="left")


def keep_weekdays(table: pd.DataFrame) -> pd.DataFrame:
    """Drops weekends and adds `weekday`, from 1 (Monday) to 5 (Friday)."""
    table = table.assign(weekday=table["date"].dt.weekday + 1)
    return table[table["weekday"] < SATURDAY]


def drop_missing_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Drops days without Strava data and days on which a counter was off."""
    table = table[table["counter_trips"] != 0]
    return table.dropna(subset=["counter_trips", "strava_trips"]).reset_index(
        drop=True
    )


def scale_to_range(values: pd.Series) -> pd.Series:
    """Scales values linearly, so that they run from 0 to 1."""
    return (values - values.min()) / (values.max() - values.min())


def add_calendar_features(table: pd.DataFrame) -> pd.DataFrame:
    """Adds the time and weather features of the model.

    Args:
        table: Has the columns `date`, `year`, `month`, `weekday` and the
            daily weather.

    Returns:
        A copy with cyclical weekday and month, scaled year and weather, and
        flags for public holidays and rain.
    """
    table = table.copy()
    for column in (*config.WEATHER_FEATURES, "year"):
        table[f"{column}_normalised"] = scale_to_range(table[column])
    weekday = 2 * np.pi * (table["weekday"] - 1) / WORKDAYS_PER_WEEK
    month = 2 * np.pi * (table["month"] - 1) / MONTHS_PER_YEAR
    table["wd_sin"], table["wd_cos"] = np.sin(weekday), np.cos(weekday)
    table["month_sin"], table["month_cos"] = np.sin(month), np.cos(month)
    table["any_rain"] = (table["precip_quantity"] > 0).astype(int)
    public_holidays = holidays.BE(years=table["year"].unique().tolist())
    table["is_holiday"] = (
        table["date"].isin(pd.to_datetime(list(public_holidays))).astype(int)
    )
    return table


def save_weather_scaler(training_days: pd.DataFrame) -> None:
    """Stores the mean and spread of the weather on the training days."""
    weather = training_days[list(config.WEATHER_FEATURES)]
    scaler = {
        "mean": weather.mean().to_dict(),
        "std": weather.std(ddof=0).to_dict(),
    }
    config.WEATHER_SCALER_FILE.write_text(
        json.dumps(scaler, indent=2), encoding="utf-8"
    )


def scale_weather(table: pd.DataFrame) -> pd.DataFrame:
    """Scales the weather with the values of the training days.

    The network only understands weather on the scale it was trained with, so
    this uses the stored values and not those of the table itself.
    """
    with open(config.WEATHER_SCALER_FILE, encoding="utf-8") as file:
        scaler = pd.DataFrame(json.load(file))
    weather = table[list(config.WEATHER_FEATURES)]
    return (weather - scaler["mean"]) / scaler["std"]


def add_lags(
    table: pd.DataFrame,
    lag_count: int,
    column: str = config.STRAVA_FEATURE,
) -> pd.DataFrame:
    """Adds the values of the previous days per segment.

    Args:
        table: One row per segment (`edge_uid`) and `date`.
        lag_count: Number of previous rows to add.
        column: Column to look back in.

    Returns:
        A copy, sorted by segment and date, with the columns `<column>_t-1` up
        to `<column>_t-<lag_count>`. They are empty where a segment has no
        earlier day.
    """
    table = table.assign(date=pd.to_datetime(table["date"]))
    table = table.sort_values(["edge_uid", "date"])
    per_edge = table.groupby("edge_uid", sort=False)[column]
    for lag in range(1, lag_count + 1):
        table[f"{column}_t-{lag}"] = per_edge.shift(lag)
    return table


def years_to_exclude(merged: pd.DataFrame) -> dict[str, list[int]]:
    """Finds the years in which a counter does not follow Strava at all.

    Args:
        merged: Daily counts and Strava trips of all counters.

    Returns:
        The years to leave out, for each counter that has any.
    """
    excluded = {}
    for (device, year), days in merged.groupby(["identifier_counter", "year"]):
        correlation = days["counter_trips"].corr(days["strava_trips"])
        if correlation <= config.MAX_EXCLUDED_CORRELATION:
            excluded.setdefault(device, []).append(year)
    return excluded


def drop_excluded_years(
    merged: pd.DataFrame, excluded: dict[str, list[int]]
) -> pd.DataFrame:
    """Drops the counter-years found by `years_to_exclude`."""
    years = merged["date"].dt.year
    is_excluded = pd.Series(False, index=merged.index)
    for device, device_years in excluded.items():
        is_device = merged["identifier_counter"] == device
        is_excluded |= is_device & years.isin(device_years)
    return merged[~is_excluded]
