"""Tests that streets get their inputs in the same form as the training data."""

import pathlib

import numpy as np
import pandas as pd
import pytest

from src import aux_utilities
from src import config
from src import network_datasets
from src import strokes

DAY_COUNT = 12


@pytest.fixture(name="days")
def _days(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pd.DataFrame:
    """Writes the daily table of one segment, with rising trips."""
    table = pd.DataFrame(
        {
            "edge_uid": 1,
            "date": pd.date_range("2024-01-01", periods=DAY_COUNT),
            "counter_region_index": 0,
            "strava_trips": np.arange(DAY_COUNT),
            config.STRAVA_FEATURE: np.arange(DAY_COUNT) / 10,
        }
    )
    for position, name in enumerate(
        (*config.CALENDAR_FEATURES, *config.WEATHER_FEATURES)
    ):
        table[name] = np.arange(DAY_COUNT) * 0.5 + position
    path = tmp_path / "enhanced.parquet"
    table.to_parquet(path)
    monkeypatch.setattr(config, "enhanced_strava_file", lambda year: path)
    monkeypatch.setattr(
        config, "WEATHER_SCALER_FILE", tmp_path / "scaler.json", raising=False
    )
    return table


def test_previous_days_have_the_same_order_as_in_training(
    days: pd.DataFrame,
) -> None:
    """The oldest day comes first and the day itself last."""
    if hasattr(aux_utilities, "save_weather_scaler"):
        aux_utilities.save_weather_scaler(days)
    _, inputs = strokes.daily_inputs(pd.Series([1]))
    trips = days[[config.STRAVA_FEATURE]].to_numpy()
    expected = network_datasets.build_windows(trips, config.SEQUENCE_LENGTH)
    width = config.SEQUENCE_LENGTH + 1
    np.testing.assert_allclose(
        inputs[config.SEQUENCE_LENGTH :, :width], expected, rtol=1e-6
    )


def test_weather_is_scaled_with_the_training_days(days: pd.DataFrame) -> None:
    """The scaling does not depend on the weather of the streets."""
    training = days.assign(
        **{name: days[name] * 3 + 5 for name in config.WEATHER_FEATURES}
    )
    aux_utilities.save_weather_scaler(training)
    _, inputs = strokes.daily_inputs(pd.Series([1]))
    weather = training[list(config.WEATHER_FEATURES)]
    expected = (
        days[list(config.WEATHER_FEATURES)] - weather.mean()
    ) / weather.std(ddof=0)
    count = len(config.WEATHER_FEATURES)
    np.testing.assert_allclose(inputs[:, -count:], expected, rtol=1e-5)


def test_windows_hold_previous_days_then_the_day_itself() -> None:
    """Checks the training windows against a small example."""
    features = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
    windows = network_datasets.build_windows(features, 2)
    assert windows.tolist() == [[1, 2, 3, 30], [2, 3, 4, 40]]


def test_series_that_is_too_short_gives_no_windows() -> None:
    """A counter with few days does not break the training set."""
    windows = network_datasets.build_windows(np.ones((3, 5)), 7)
    assert windows.shape == (0, 12)


def test_defective_counter_year_is_dropped_only_for_that_counter() -> None:
    """A year goes when the count moves against Strava."""
    dates = pd.date_range("2023-01-02", periods=5).append(
        pd.date_range("2024-01-01", periods=5)
    )
    rising, falling = np.arange(5), np.arange(5)[::-1]
    tables = [
        pd.DataFrame(
            {
                "date": dates,
                "year": dates.year,
                "identifier_counter": name,
                "strava_trips": np.r_[rising, rising],
                "counter_trips": np.r_[first, rising],
            }
        )
        for name, first in (("good", rising), ("bad", falling))
    ]
    merged = pd.concat(tables, ignore_index=True)
    excluded = aux_utilities.years_to_exclude(merged)
    kept = aux_utilities.drop_excluded_years(merged, excluded)
    assert excluded == {"bad": [2023]}
    assert kept.groupby("identifier_counter").size().to_dict() == {
        "good": 10,
        "bad": 5,
    }
