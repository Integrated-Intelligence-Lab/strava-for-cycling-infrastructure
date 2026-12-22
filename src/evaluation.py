"""Measures errors on the test days of the counters."""

import numpy as np
import pandas as pd

from src import config
from src import loading_datasets
from src import network

BOOTSTRAP_ROUNDS = 2000


def load_days(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Loads the counter, Strava trips and count of each day in a set.

    Args:
        name: `train`, `val` or `test`.

    Returns:
        One row per day, and the matching model inputs.
    """
    with np.load(config.NETWORK_DIR / f"{name}_minmax.npz") as arrays:
        inputs = arrays["inputs"]
        counter_ids = arrays["counter_ids"]
        targets = arrays["targets"]
    counted = network.to_cyclists(
        targets, counter_ids, network.load_counter_ranges()
    )
    days = pd.DataFrame(
        {
            "counter": counter_ids,
            "strava": inputs[:, config.SEQUENCE_LENGTH],
            "counted": counted,
        }
    )
    return days, inputs


def predict_with_line(training: pd.DataFrame, days: pd.DataFrame) -> np.ndarray:
    """Fits a line per counter on the training days and applies it."""
    predicted = np.empty(len(days))
    for counter, group in training.groupby("counter"):
        line = np.polyfit(group["strava"], group["counted"], deg=1)
        is_counter = (days["counter"] == counter).to_numpy()
        predicted[is_counter] = np.polyval(line, days["strava"][is_counter])
    return predicted


def nearest_other_counters() -> pd.Series:
    """Returns for each counter id the id of the closest other counter."""
    counters = loading_datasets.loading_bike_counters().set_index("id")
    distances = counters.geometry.apply(counters.distance)
    values = distances.to_numpy(copy=True)
    np.fill_diagonal(values, np.inf)
    return pd.Series(
        counters.index[values.argmin(axis=1)], index=counters.index
    )


def difference_interval(
    first_errors: pd.Series, second_errors: pd.Series, counters: pd.Series
) -> tuple[float, float]:
    """Returns a 95% interval for the difference in mean error.

    Days of one counter resemble each other, so whole counters are drawn.

    Args:
        first_errors: Error per day of the first model.
        second_errors: Error per day of the second model.
        counters: Counter of each day.

    Returns:
        Lower and upper end for the first minus the second.
    """
    per_counter = (
        (first_errors - second_errors).groupby(counters).agg(["sum", "count"])
    ).to_numpy()
    generator = np.random.default_rng(0)
    drawn = generator.integers(
        len(per_counter), size=(BOOTSTRAP_ROUNDS, len(per_counter))
    )
    totals = per_counter[drawn].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return low, high


def test_predictions() -> pd.DataFrame:
    """Predicts the test days of all counters in three ways.

    Returns:
        One row per day with the `counter`, the `counted` cyclists, and the
        predictions of the network (`network`), of a straight line (`line`) and
        of the network with the head of the nearest other counter (`borrowed`).
    """
    training, _ = load_days("train")
    test, inputs = load_days("test")
    ranges = network.load_counter_ranges()
    model = network.load_model()
    borrowed = test["counter"].map(nearest_other_counters())
    return test.assign(
        network=network.predict(model, inputs, test["counter"], ranges),
        line=predict_with_line(training, test),
        borrowed=network.predict(model, inputs, borrowed, ranges),
    )
