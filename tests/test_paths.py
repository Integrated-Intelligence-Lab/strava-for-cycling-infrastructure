"""Tests the selection of separated paths."""

import geopandas as gpd
import shapely

from scripts.preprocessing import select_separated_paths
from src import config

SEPARATED, PAINTED = "Tweerichtingsfietspad", "Gemarkeerd fietspad"


def _select(lines: dict[str, list], kind: str = SEPARATED) -> gpd.GeoDataFrame:
    network = gpd.GeoDataFrame(
        {"name": list(lines), "type_nl": kind},
        geometry=[shapely.LineString(line) for line in lines.values()],
        crs=config.LAMBERT_72,
    )
    region = gpd.GeoDataFrame(
        geometry=[shapely.box(0, 0, 100, 100)], crs=config.LAMBERT_72
    )
    selected = select_separated_paths.select_paths(network, region, [SEPARATED])
    return selected.set_index("name").geometry


def test_path_across_the_border_is_cut_and_not_dropped() -> None:
    """The part inside the region stays."""
    selected = _select({"crossing": [(50, 50), (150, 50)]})
    assert selected["crossing"].equals(
        shapely.LineString([(50, 50), (100, 50)])
    )


def test_path_inside_stays_whole_and_path_outside_is_left_out() -> None:
    """Paths that do not cross the border are not changed."""
    selected = _select(
        {
            "inside": [(10, 10), (20, 20)],
            "outside": [(110, 0), (120, 0)],
            "touching": [(100, 50), (150, 50)],
        }
    )
    assert selected.index.tolist() == ["inside"]
    assert (
        selected["inside"].length
        == shapely.LineString([(10, 10), (20, 20)]).length
    )


def test_other_types_are_left_out() -> None:
    """Painted lanes are not separated from traffic."""
    assert _select({"lane": [(10, 10), (20, 20)]}, PAINTED).empty
