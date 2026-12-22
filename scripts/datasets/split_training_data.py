"""Splits the counter data into training, validation and test sets.

Usage:
    uv run python scripts/datasets/split_training_data.py

Each counter is split in time: the first days train the model, the last days
test it.
"""

import argparse
import logging
import pathlib
import pickle

import numpy as np
import pandas as pd

from src import aux_utilities
from src import config
from src import network_datasets

TRAIN_SHARE = 0.85
VALIDATION_SHARE = 0.05


def load_merged() -> pd.DataFrame:
    """Loads the counter data without the defective years, in time order."""
    merged = pd.read_csv(config.MERGED_FILE, parse_dates=["date"])
    with open(config.EXCLUDED_YEARS_FILE, "rb") as file:
        merged = aux_utilities.drop_excluded_years(merged, pickle.load(file))
    return merged.sort_values(
        ["identifier_counter_int", "date"], ignore_index=True
    )


def split_rows(counter_ids: pd.Series) -> dict[str, np.ndarray]:
    """Divides the rows of each counter over the three sets.

    Args:
        counter_ids: Counter of each row. The rows of a counter follow each
            other in time order.

    Returns:
        The row numbers of each set.
    """
    rows = {"train": [], "val": [], "test": []}
    for positions in counter_ids.groupby(counter_ids).indices.values():
        # The first days have no complete history and serve as history only.
        usable = positions[: -config.SEQUENCE_LENGTH]
        train_end = int(TRAIN_SHARE * len(usable))
        validation_end = int((TRAIN_SHARE + VALIDATION_SHARE) * len(usable))
        rows["train"].append(usable[:train_end])
        rows["val"].append(usable[train_end:validation_end])
        rows["test"].append(usable[validation_end:])
    return {name: np.concatenate(parts) for name, parts in rows.items()}


def make_features(
    merged: pd.DataFrame, training_rows: np.ndarray, normalization: str
) -> np.ndarray:
    """Builds the features of each day, Strava trips first.

    Args:
        merged: Output of `load_merged`.
        training_rows: Rows of the training set. Only these decide the scaling.
        normalization: How trips are scaled, `minmax` or `log`.

    Returns:
        One row per day.
    """
    strava = merged[config.STRAVA_FEATURE]
    if normalization == "log":
        training = merged["strava_trips_log"].iloc[training_rows]
        strava = merged["strava_trips_log"] - training.mean()
        strava /= training.std(ddof=0)
    return np.column_stack(
        [
            strava,
            merged[list(config.CALENDAR_FEATURES)],
            aux_utilities.scale_weather(merged),
        ]
    ).astype(np.float32)


def build_sets(
    merged: pd.DataFrame, normalization: str
) -> dict[str, dict[str, np.ndarray]]:
    """Builds the arrays of the three sets and stores the weather scaling.

    Args:
        merged: Output of `load_merged`.
        normalization: How trips are scaled, `minmax` or `log`.

    Returns:
        For each set the `inputs`, `targets` and `counter_ids`.
    """
    target = {"log": "counter_trips_log", "minmax": "counter_trips_normalised"}
    targets = merged[target[normalization]].to_numpy(np.float32)
    counter_ids = merged["identifier_counter_int"].to_numpy()
    rows = split_rows(merged["identifier_counter_int"])
    aux_utilities.save_weather_scaler(merged.iloc[rows["train"]])
    features = make_features(merged, rows["train"], normalization)
    history = config.SEQUENCE_LENGTH
    return {
        name: {
            "inputs": network_datasets.build_windows(
                features[set_rows], history
            ),
            "targets": targets[set_rows][history:],
            "counter_ids": counter_ids[set_rows][history:],
        }
        for name, set_rows in rows.items()
    }


def main() -> None:
    """Builds the sets and writes one file for each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--normalization", choices=["minmax", "log"], default="minmax"
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=config.NETWORK_DIR
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, arrays in build_sets(load_merged(), args.normalization).items():
        path = args.output / f"{name}_{args.normalization}.npz"
        np.savez_compressed(path, **arrays)
        logging.info("%s: %d days", path.name, len(arrays["targets"]))


if __name__ == "__main__":
    main()
