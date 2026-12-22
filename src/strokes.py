"""Selects the busiest streets without a path and estimates their volume."""

from collections.abc import Sequence
import pathlib

import geopandas as gpd
import momepy
import numpy as np
import pandas as pd

from src import aux_utilities
from src import config
from src import network

START_EDGE_COUNT = 500
EDGE_STEP = 100
MAX_ITERATIONS = 50
MIN_ANGLE_DEG = 160


def add_trips(
    edges: gpd.GeoDataFrame, year: int = config.STUDY_YEAR
) -> gpd.GeoDataFrame:
    """Adds the weekday trips of a year to each segment, in `strava_trips`."""
    trips = pd.read_parquet(
        config.enhanced_strava_file(year), columns=["edge_uid", "strava_trips"]
    )
    yearly = trips.groupby("edge_uid")["strava_trips"].sum()
    return edges.assign(strava_trips=edges["edge_uid"].map(yearly).fillna(0.0))


def load_edges_without_path() -> gpd.GeoDataFrame:
    """Loads the segments without a separated path, with their trips."""
    return add_trips(gpd.read_parquet(config.EDGES_WITHOUT_PATH_FILE))


def _build_strokes(
    edges: gpd.GeoDataFrame,
) -> tuple[pd.Series, gpd.GeoDataFrame]:
    """Joins segments that continue in the same direction into strokes."""
    coins = momepy.COINS(edges, angle_threshold=MIN_ANGLE_DEG)
    stroke_of_edge = pd.Series(
        coins.stroke_attribute().values, index=edges.index, name="stroke_index"
    )
    strokes = coins.stroke_gdf()
    strokes["length"] = strokes.length
    strokes["median_total_strava_trips"] = (
        edges["strava_trips"].groupby(stroke_of_edge).median()
    )
    return stroke_of_edge, strokes


def busiest_strokes(
    edges: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Finds the busiest strokes that are long enough.

    Strokes are built from the busiest segments only. Segments are added until
    the selection no longer changes.

    Args:
        edges: Segments with `edge_uid` and `strava_trips`.

    Returns:
        The selected strokes, their segments with a `stroke_index`, and all
        strokes of the last round. The number of segments in that round is in
        the `edge_count` attribute of the last table.

    Raises:
        RuntimeError: The selection keeps changing.
    """
    ranked = edges.sort_values("strava_trips", ascending=False)
    ranked = ranked.reset_index(drop=True)
    previous = None
    for iteration in range(MAX_ITERATIONS):
        candidates = ranked.head(START_EDGE_COUNT + iteration * EDGE_STEP)
        stroke_of_edge, strokes = _build_strokes(candidates)
        long_enough = strokes[strokes["length"] > config.MIN_STROKE_LENGTH_M]
        selected = long_enough.nlargest(
            config.STROKE_COUNT, "median_total_strava_trips"
        )
        if set(selected.index) == previous:
            break
        previous = set(selected.index)
    else:
        raise RuntimeError("The selection of strokes did not settle.")

    members = candidates.assign(stroke_index=stroke_of_edge)
    members = members[members["stroke_index"].isin(selected.index)]
    strokes.attrs["edge_count"] = len(candidates)
    return selected, members, strokes


def daily_inputs(edge_uids: pd.Series) -> tuple[pd.DataFrame, np.ndarray]:
    """Builds the model inputs of a selection of segments.

    The order and the scaling are the same as in the training data: first the
    previous days from oldest to most recent, then the day itself.

    Args:
        edge_uids: Segments to build the inputs for.

    Returns:
        One row per segment and day, and the matching model inputs.
    """
    weather = list(config.WEATHER_FEATURES)
    calendar = list(config.CALENDAR_FEATURES)
    path = config.enhanced_strava_file(config.STUDY_YEAR)
    days = pd.read_parquet(
        path,
        columns=[
            "edge_uid",
            "date",
            "counter_region_index",
            "strava_trips",
            config.STRAVA_FEATURE,
            *calendar,
            *weather,
        ],
        filters=[("edge_uid", "in", set(edge_uids))],
    )
    days = aux_utilities.add_lags(days, config.SEQUENCE_LENGTH)
    lags = [
        f"{config.STRAVA_FEATURE}_t-{lag}"
        for lag in range(config.SEQUENCE_LENGTH, 0, -1)
    ]
    inputs = np.hstack(
        [
            days[[*lags, config.STRAVA_FEATURE, *calendar]],
            aux_utilities.scale_weather(days),
        ]
    ).astype(np.float32)
    return days, inputs


def predict_daily_volumes(
    members: pd.DataFrame,
    model_files: Sequence[pathlib.Path] = (config.MODEL_FILE,),
) -> pd.DataFrame:
    """Estimates how many cyclists a counter on each stroke would register.

    Args:
        members: Segments with their `edge_uid` and `stroke_index`.
        model_files: Trained networks to use, by default the published one.

    Returns:
        The median over the segments of a stroke, for each `stroke_index` and
        `date`, with one column per network, named after its position.
    """
    days, inputs = daily_inputs(members["edge_uid"])
    ranges = network.load_counter_ranges()
    predicted = {
        position: network.predict(
            network.load_model(path),
            inputs,
            days["counter_region_index"] + 1,
            ranges,
        )
        for position, path in enumerate(model_files)
    }
    stroke_of_edge = members.set_index("edge_uid")["stroke_index"]
    return (
        pd.DataFrame(predicted, index=days.index)
        .assign(
            date=days["date"],
            stroke_index=days["edge_uid"].map(stroke_of_edge),
        )
        .groupby(["stroke_index", "date"])
        .median()
    )


def counter_daily_volumes(year: int = config.STUDY_YEAR) -> pd.DataFrame:
    """Loads the daily counts of all counters in a year, weekdays only."""
    counts = pd.read_csv(
        config.MERGED_FILE,
        usecols=["date", "identifier_counter", "counter_trips"],
        parse_dates=["date"],
    )
    return counts[counts["date"].dt.year == year]


def network_length_km(paths: gpd.GeoDataFrame) -> float:
    """Returns the length of the paths, counting two-way paths double."""
    is_two_way = paths["type_nl"].isin(config.TWO_WAY_TYPES)
    return (paths.length * np.where(is_two_way, 2, 1)).sum() / 1000
