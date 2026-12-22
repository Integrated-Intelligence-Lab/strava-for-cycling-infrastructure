"""Tests where lines are drawn on the aerial photos."""

import geopandas as gpd
import pytest
import shapely

from src import aerial_photos
from src import config

PHOTO = {"center": [150_000, 170_000], "half_height_m": 60}


def test_line_through_the_center() -> None:
    """A line to the north runs up the middle, 60 m from edge to edge."""
    line = shapely.LineString([(150_000, 169_000), (150_000, 171_000)])
    lines = aerial_photos.lines_in_photo(
        PHOTO, gpd.GeoSeries([line], crs=config.LAMBERT_72)
    )
    assert len(lines) == 1
    (x_start, y_start), (x_end, y_end) = lines[0]
    assert x_start == pytest.approx(525, abs=2)
    assert x_end == pytest.approx(525, abs=2)
    # The line continues 10 m outside the photo, which is 58 pixels.
    assert y_start == pytest.approx(758, abs=2)
    assert y_end == pytest.approx(-58, abs=2)


def test_line_elsewhere_is_left_out() -> None:
    """A line outside the photo gives nothing to draw."""
    line = shapely.LineString([(151_000, 169_000), (151_000, 171_000)])
    assert not aerial_photos.lines_in_photo(
        PHOTO, gpd.GeoSeries([line], crs=config.LAMBERT_72)
    )
