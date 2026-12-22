"""Tests the matching of segments and paths."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from src import geospatial_utilities
from src import matching

SETTINGS = matching.Settings(buffer_m=4, min_ratio=0.5, max_angle_deg=20)
PATHS = gpd.GeoSeries([shapely.LineString([(0, 0), (100, 0)])])


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ([(0, 3), (100, 3)], True),
        ([(100, 3), (0, 3)], True),
        ([(0, 30), (100, 30)], False),
        ([(50, -50), (50, 50)], False),
        ([(90, 1), (190, 1)], False),
    ],
    ids=["beside", "opposite direction", "too far", "crossing", "mostly past"],
)
def test_match_needs_overlap_and_direction(line: list, expected: bool) -> None:
    """A segment matches when most of it runs along the path."""
    edges = gpd.GeoSeries([shapely.LineString(line)])
    matched = matching.match_edges(edges, PATHS, SETTINGS)
    assert matched.tolist() == [expected]


def test_angles_ignore_the_drawing_direction() -> None:
    """The largest possible angle between two lines is 90 degrees."""
    angles = geospatial_utilities.angle_between(
        np.array([0, 170, 10, 0]), np.array([90, 10, 170, 180])
    )
    assert angles.tolist() == [90, 20, 20, 0]


def test_scores_are_perfect_for_identical_lines() -> None:
    """Lines on top of each other cover each other fully."""
    scores = matching.measure_distances(PATHS, PATHS).scores(sigma_m=4)
    assert scores == pytest.approx(dict.fromkeys(matching.SCORES, 1.0))
