"""Tests that the published results can be reproduced.

Uses the published inputs in data/paper_v1. The paper gave the network the
previous days in reverse and scaled the weather with all of 2024. This is
repeated here on purpose. The website uses the corrected inputs.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from src import config
from src import loading_datasets
from src import network
from src import strokes

PAPER_DIR = config.DATA_DIR / "paper_v1"
MISSING_LINKS = {3, 8, 29, 39, 52, 67, 77, 83, 86, 87, 91, 94, 108, 123}
INDEPENDENT = {
    14,
    31,
    37,
    41,
    42,
    47,
    54,
    73,
    76,
    79,
    88,
    89,
    96,
    101,
    106,
    149,
}
MARIEMONT = 8

pytestmark = pytest.mark.data


@pytest.fixture(name="published", scope="module")
def _published() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Selects the streets from the published segments."""
    edges = gpd.read_file(PAPER_DIR / "strava_edges_without_infrastructure.shp")
    edges = edges.astype({"edge_uid": "int64"})
    selected, members, _ = strokes.busiest_strokes(strokes.add_trips(edges))
    return selected, members


def test_streets_and_lengths(
    published: tuple[gpd.GeoDataFrame, gpd.GeoDataFrame],
) -> None:
    """The 30 streets and their lengths are those of the paper."""
    selected, _ = published
    assert set(selected.index) == MISSING_LINKS | INDEPENDENT
    length_km = selected.length / 1000
    assert length_km[list(MISSING_LINKS)].sum() == pytest.approx(9.70, abs=5e-3)
    assert length_km[list(INDEPENDENT)].sum() == pytest.approx(12.48, abs=5e-3)


def test_length_of_the_path_network() -> None:
    """The separated paths measure 379.8 km."""
    paths = loading_datasets.loading_separated_bike_infrastructure(
        PAPER_DIR / "separated_bike_infra.csv"
    )
    assert strokes.network_length_km(paths) == pytest.approx(379.80, abs=5e-3)


def test_estimate_for_the_busiest_street(
    published: tuple[gpd.GeoDataFrame, gpd.GeoDataFrame],
) -> None:
    """Quai de Mariemont gets 6,516 cyclists on an average weekday."""
    members = published[1]
    members = members[members["stroke_index"] == MARIEMONT]
    days, inputs = strokes.daily_inputs(members["edge_uid"])
    history = config.SEQUENCE_LENGTH
    inputs[:, :history] = inputs[:, history - 1 :: -1]
    weather = list(config.WEATHER_FEATURES)
    all_days = pd.read_parquet(
        config.enhanced_strava_file(config.STUDY_YEAR), columns=weather
    )
    scaled = (days[weather] - all_days.mean()) / all_days.std(ddof=0)
    inputs[:, -len(weather) :] = scaled
    predicted = network.predict(
        network.load_model(),
        inputs,
        days["counter_region_index"] + 1,
        network.load_counter_ranges(),
    )
    per_day = days.assign(predicted=predicted).groupby("date")["predicted"]
    assert np.round(per_day.median().mean()) == 6516
