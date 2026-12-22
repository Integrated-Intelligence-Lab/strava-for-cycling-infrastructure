"""Tests how normal views are cut out of 360-degree photos."""

import numpy as np
import pytest

from src import street_views


@pytest.mark.parametrize(
    ("center_heading", "heading", "expected"),
    [(0, 0, 180), (0, 90, 270), (90, 0, 90), (350, 10, 200)],
)
def test_view_looks_in_the_right_direction(
    center_heading: float, heading: float, expected: int
) -> None:
    """The middle of the view shows the asked direction.

    Each column of the test photo holds its own number, one per degree.
    """
    panorama = np.tile(np.arange(360)[:, None], (180, 1, 1))
    view = street_views.view_from_panorama(panorama, center_heading, heading)
    assert view.shape[:2] == (street_views.HEIGHT_PX, street_views.WIDTH_PX)
    middle = view[street_views.HEIGHT_PX // 2, street_views.WIDTH_PX // 2, 0]
    assert middle == pytest.approx(expected, abs=1)


def test_view_looks_slightly_down() -> None:
    """The middle of the view lies below the horizon."""
    panorama = np.tile(np.arange(180)[:, None, None], (1, 360, 1))
    view = street_views.view_from_panorama(panorama, 0, 0)
    middle = view[street_views.HEIGHT_PX // 2, street_views.WIDTH_PX // 2, 0]
    assert middle == pytest.approx(90 - street_views.PITCH_DEG, abs=1)
