"""Tests the results file and the page."""

import copy
import json
import re

import geopandas as gpd
import pytest
import shapely

from scripts import export_site_data
from src import config

SITE_DIR = export_site_data.SITE_DIR


def test_every_number_in_the_text_is_filled_in() -> None:
    """The script knows all values that the template asks for."""
    template = (SITE_DIR / "template.html").read_text("utf-8")
    script = (SITE_DIR / "page.js").read_text("utf-8")
    names = set(re.findall(r'data-value="(\w+)"', template))
    block = script[script.index("const values = {") :]
    known = set(re.findall(r"^    (\w+)[:,]", block, flags=re.MULTILINE))
    assert names and names <= known


def test_street_without_label_stops_the_build() -> None:
    """A new street needs a name and a type first."""
    street = gpd.GeoDataFrame(
        geometry=[shapely.LineString([(0, 0), (300, 0)])], crs=config.LAMBERT_72
    )
    with pytest.raises(ValueError, match=r"streets\.json"):
        export_site_data.match_labels(street)


def test_page_holds_the_given_results() -> None:
    """The page takes its numbers from the results and nowhere else."""
    page = export_site_data.fill_template({"est": "</script>4321"}, {})
    assert r'{"est":"\u003c/script>4321"}' in page
    assert not re.search(r"/\*(STYLE|SCRIPT|RESULTS|BASEMAP|PHOTOS)\*/", page)


@pytest.fixture(name="results")
def _results() -> dict:
    """Loads the current results."""
    if not export_site_data.DATA_FILE.exists():
        pytest.skip("needs site/data.json")
    return json.loads(export_site_data.DATA_FILE.read_text("utf-8"))


@pytest.mark.parametrize(
    "fault", ["none", "volume", "missing", "leak", "text", "photo"]
)
def test_incomplete_results_stop_the_build(results: dict, fault: str) -> None:
    """Every kind of fault is noticed."""
    origin = json.loads((SITE_DIR / "basemap.json").read_text("utf-8"))[
        "origin"
    ]
    region = shapely.box(100_000, 100_000, 200_000, 200_000)
    results = copy.deepcopy(results)
    if fault == "none":
        export_site_data.check_results(results, region, origin)
        return
    if fault == "volume":
        results["streets"][3]["est"] = 0
    elif fault == "missing":
        results["counters"][0]["c"][0] = float("nan")
    elif fault == "leak":
        results["streets"][0]["edge_uid"] = 1
    elif fault == "text":
        results["counters"][0]["day"] = 10 * results["streets"][0]["high"]
    elif fault == "photo":
        results["photos"][0]["busy"] = []
    with pytest.raises(ValueError):
        export_site_data.check_results(results, region, origin)


def test_share_of_trips_on_the_road() -> None:
    """Trips are averaged over the length and compared with the path."""
    road = shapely.LineString([(0, 0), (300, 0)])
    segments = gpd.GeoDataFrame(
        {"strava_trips": [100, 400, 700, 9999]},
        geometry=[
            shapely.LineString([(0, 0), (200, 0)]),
            shapely.LineString([(200, 0), (300, 0)]),
            shapely.LineString([(0, 6), (300, 6)]),
            shapely.LineString([(0, 50), (300, 50)]),
        ],
        crs=config.LAMBERT_72,
    )
    paths = gpd.GeoDataFrame(
        geometry=[shapely.LineString([(0, 5), (300, 5)])], crs=config.LAMBERT_72
    )
    # On the road (2 * 100 + 400) / 3 = 200, on the path 700.
    assert export_site_data.road_share_pct(road, segments, paths) == 22
