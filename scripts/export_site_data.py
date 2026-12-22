"""Builds the website: one results file and one self-contained page.

Usage:
    uv run python scripts/export_site_data.py [--page-only]

Writes two files, which git ignores:
    site/data.json: all results. The presentation figures read the same file.
    site/brussels-cycling.html: the page, filled with these results.

Both hold results derived from Strava Metro and may only be published after
Strava has reviewed them. They contain one yearly figure per street and
monthly indices per counter, but no trips per segment and no daily Strava
values. The aerial photos show where some segments run.
"""

import argparse
import base64
import datetime
import json
import logging
import pathlib
import pickle
import re
import subprocess

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from src import aerial_photos
from src import aux_utilities
from src import config
from src import evaluation
from src import loading_datasets
from src import strokes

SITE_DIR = pathlib.Path(__file__).resolve().parents[1] / "site"
DATA_FILE = SITE_DIR / "data.json"
PAGE_FILE = SITE_DIR / "brussels-cycling.html"

STREET_TYPES = ("missing", "independent")
PHOTO_GROUPS = ("clear", "beside", "doubt")
# A separated path runs beside a street when it is this close over more than
# this share of the street.
PATH_BESIDE_M = 10
MIN_BESIDE_SHARE = 0.5
# A segment lies on a path when it stays this close to it.
ON_PATH_M = 3
PHOTO_SOURCES = {"mobility", "photo", "osm"}
SOURCE_ANSWERS = {"yes", "partly", "no"}
# Other Strava lines are drawn when they have at least this share of the trips
# of the busy line.
MIN_OTHER_TRIPS_SHARE = 0.05
# A street with a separated path this close, over more than this share of its
# length, is not a clear case, unless the authors confirmed it.
PATH_NEARBY_M = 20
MAX_CLEAR_PATH_SHARE = 0.5
MIN_DAYS_PER_MONTH = 8
# A municipality is named when it holds at least this share of the street.
MIN_MUNICIPALITY_SHARE = 0.25
# How far a street may differ from its label.
MAX_LABEL_DISTANCE_M = 10
MAX_LENGTH_DIFFERENCE = 0.05
# Street of the story on the page. The text says that about as many people ride
# there as at the busiest counter.
STORY_STREET_ID = 8
CLOSE_FACTOR = 1.5
OUTLINE_TOLERANCE_M = 6
LINE_TOLERANCE_M = 2
# Fields that would reveal single Strava segments.
FORBIDDEN = re.compile(r"edge_?uid|osm_?id|strava_trips", re.IGNORECASE)


def to_flat_line(line: shapely.LineString, origin: list[float]) -> list[int]:
    """Lists the coordinates of a line in whole metres from the origin."""
    points = np.rint(np.asarray(line.coords)[:, :2] - origin).astype(int)
    is_new = np.any(np.diff(points, axis=0) != 0, axis=1)
    return points[np.r_[True, is_new]].ravel().tolist()


def to_rings(
    geometry: shapely.Geometry, origin: list[float]
) -> list[list[int]]:
    """Lists the simplified outlines of a (Multi)Polygon."""
    return [
        to_flat_line(polygon.exterior, origin)
        for polygon in shapely.get_parts(geometry.simplify(OUTLINE_TOLERANCE_M))
    ]


def match_labels(selected: gpd.GeoDataFrame) -> dict[int, dict]:
    """Finds the name and type of each street in streets.json.

    Args:
        selected: The selected strokes.

    Returns:
        The label for each stroke index.

    Raises:
        ValueError: A street has no label, or no longer resembles it.
    """
    with open(SITE_DIR / "streets.json", encoding="utf-8") as file:
        labels = json.load(file)["streets"]
    matches, problems = {}, []
    for index, line in selected.geometry.items():
        candidates = [
            label
            for label in labels
            if line.distance(shapely.Point(label["point"]))
            <= MAX_LABEL_DISTANCE_M
            and abs(line.length / label["length_m"] - 1)
            <= MAX_LENGTH_DIFFERENCE
        ]
        middle = line.interpolate(0.5, normalized=True)
        where = f"{line.length:.0f} m around {middle.x:.0f}, {middle.y:.0f}"
        if len(candidates) != 1:
            problems.append(
                f"{len(candidates)} labels for the street of {where}"
            )
        elif (
            not candidates[0]["name_fr"]
            or not candidates[0]["name_nl"]
            or candidates[0]["type"] not in STREET_TYPES
        ):
            problems.append(f"no name or type for the street of {where}")
        else:
            matches[index] = candidates[0]
    if problems:
        raise ValueError("Check site/streets.json:\n" + "\n".join(problems))
    return matches


def main_municipalities(
    line: shapely.LineString, municipalities: gpd.GeoDataFrame
) -> list[str]:
    """Names the municipalities of a street, the most important first."""
    shares = municipalities.intersection(line).length / line.length
    shares = shares[shares > MIN_MUNICIPALITY_SHARE]
    order = shares.sort_values(ascending=False).index
    return municipalities.loc[order, "NAME_FRE"].tolist()


def build_streets(
    selected: gpd.GeoDataFrame,
    volumes: pd.DataFrame,
    municipalities: gpd.GeoDataFrame,
    origin: list[float],
) -> list[dict]:
    """Collects all results per street, the busiest first.

    Args:
        selected: The selected strokes.
        volumes: Estimated cyclists per stroke and day, with one column per
            trained network, the published one first.
        municipalities: Outlines of the municipalities.
        origin: Origin of the coordinates on the page.

    Returns:
        One dictionary per street.
    """
    labels = match_labels(selected)
    estimates = volumes.groupby("stroke_index").mean()
    day_count = volumes.index.unique("date").size
    streets = []
    for index, stroke in selected.iterrows():
        line, label = stroke.geometry, labels[index]
        streets.append(
            {
                "id": label["id"],
                "fr": label["name_fr"],
                "nl": label["name_nl"],
                "section": label["section"],
                "type": label["type"],
                "m": round(line.length),
                "mun": main_municipalities(line, municipalities),
                "strava": round(
                    stroke["median_total_strava_trips"] / day_count
                ),
                "est": round(estimates.loc[index, 0]),
                "low": round(estimates.loc[index].min()),
                "high": round(estimates.loc[index].max()),
                "line": to_flat_line(line.simplify(LINE_TOLERANCE_M), origin),
            }
        )
    return sorted(streets, key=lambda street: -street["est"])


def other_strava_lines(
    stroke: pd.Series, segments: gpd.GeoDataFrame
) -> gpd.GeoSeries:
    """Finds the Strava segments that are not part of a street.

    Args:
        stroke: One of the selected strokes.
        segments: All segments with their yearly trips.

    Returns:
        The other segments that carry a fair number of trips.
    """
    min_trips = MIN_OTHER_TRIPS_SHARE * stroke["median_total_strava_trips"]
    is_own = segments.within(stroke.geometry.buffer(1))
    is_used = segments["strava_trips"] >= min_trips
    return segments.geometry[is_used & ~is_own]


def road_share_pct(
    line: shapely.LineString,
    segments: gpd.GeoDataFrame,
    paths: gpd.GeoDataFrame,
) -> int:
    """Compares the trips on a street with those on the path beside it.

    Args:
        line: The street.
        segments: All segments with their yearly trips.
        paths: The separated paths.

    Returns:
        The share of the trips that is on the street, in percent.
    """
    zone = line.buffer(PATH_BESIDE_M + ON_PATH_M)
    nearby = segments[segments.within(zone)]
    is_own = nearby.within(line.buffer(1))
    path_zone = paths[paths.intersects(zone)].unary_union.buffer(ON_PATH_M)
    is_on_path = nearby.within(path_zone) & ~is_own
    # Weighted by length, because a street has many short segments.
    on_street, on_path = (
        np.average(part["strava_trips"], weights=part.length)
        for part in (nearby[is_own], nearby[is_on_path])
    )
    return round(100 * on_street / (on_street + on_path))


def build_photos(
    selected: gpd.GeoDataFrame, paths: gpd.GeoDataFrame
) -> list[dict]:
    """Collects the lines to draw on the aerial photo of each street.

    Args:
        selected: The selected strokes.
        paths: The separated paths.

    Returns:
        One dictionary per photo, with lines in pixels.

    Raises:
        ValueError: A street has no photo, is in the wrong group, or lacks
            what each source says.
    """
    photos = json.loads((SITE_DIR / "photos.json").read_text("utf-8"))["photos"]
    photos_by_street = {photo["street"]: photo for photo in photos}
    near_path = paths.unary_union.buffer(PATH_BESIDE_M)
    segments = strokes.add_trips(
        loading_datasets.load_strava_edges().rename(
            columns={"edgeUID": "edge_uid"}
        )
    )
    results, problems = [], []
    for index, label in match_labels(selected).items():
        line, street_id = selected.geometry[index], label["id"]
        photo = photos_by_street.get(street_id)
        if photo is None:
            problems.append(f"no photo of street {street_id}")
            continue
        path_share = line.intersection(near_path).length / line.length
        is_beside = path_share > MIN_BESIDE_SHARE
        if is_beside != (photo["group"] == "beside"):
            problems.append(
                f"street {street_id} has a separated path beside "
                f"{path_share:.0%} of it, but is in '{photo['group']}'"
            )
        sources = photo.get("sources", {})
        if photo["group"] != "clear" and sources.keys() != PHOTO_SOURCES:
            problems.append(f"sources missing for street {street_id}")
        if any(s["separated"] not in SOURCE_ANSWERS for s in sources.values()):
            problems.append(f"unknown answer of a source, street {street_id}")
        busy = gpd.GeoSeries([line], crs=selected.crs)
        others = busy.iloc[:0]
        if photo["group"] != "clear":
            others = other_strava_lines(selected.loc[index], segments)
        road_share = None
        if is_beside:
            road_share = road_share_pct(line, segments, paths)
        results.append(
            {
                "street": street_id,
                "group": photo["group"],
                "caption": photo["caption"],
                "sources": sources,
                "road_pct": road_share,
                "width_m": aerial_photos.photo_width_m(photo),
                "busy": aerial_photos.lines_in_photo(photo, busy),
                "others": aerial_photos.lines_in_photo(photo, others),
                "paths": aerial_photos.lines_in_photo(photo, paths.geometry),
            }
        )
    if problems:
        raise ValueError("Check site/photos.json:\n" + "\n".join(problems))
    return results


def tidy_road_name(name: str) -> str:
    """Removes the postal code and municipality from an address."""
    return re.split(r"\s+-\s+\d{4}\b", name)[0].strip()


def monthly_index(
    days: pd.DataFrame, column: str, months: pd.PeriodIndex
) -> list[int | None]:
    """Returns the mean of each month, where 100 is the mean of all months."""
    per_month = days.groupby(days["date"].dt.to_period("M"))[column]
    means = per_month.mean()[per_month.count() >= MIN_DAYS_PER_MONTH]
    index = (100 * means / means.mean()).reindex(months)
    return [None if pd.isna(value) else round(value) for value in index]


def build_counters(origin: list[float]) -> tuple[list[dict], pd.PeriodIndex]:
    """Collects all results per counter, the busiest first.

    Args:
        origin: Origin of the coordinates on the page.

    Returns:
        One dictionary per counter, and the months of the indices.
    """
    metadata = pd.read_csv(
        config.COUNTERS_DIR / "raw" / "_counters_metadata.csv",
        index_col="device_name",
    )
    points = loading_datasets.loading_bike_counters()
    points = points.set_index("device_name").geometry
    days = pd.read_csv(
        config.MERGED_FILE,
        parse_dates=["date"],
        usecols=["date", "identifier_counter", "counter_trips", "strava_trips"],
    )
    with open(config.EXCLUDED_YEARS_FILE, "rb") as file:
        days = aux_utilities.drop_excluded_years(days, pickle.load(file))
    recent = strokes.counter_daily_volumes().groupby("identifier_counter")
    daily_means = recent["counter_trips"].mean()
    months = pd.period_range(
        f"{config.YEARS[0]}-01", days["date"].max(), freq="M"
    )
    counters = [
        {
            "id": device,
            "fr": tidy_road_name(metadata.loc[device, "road_fr"]),
            "nl": tidy_road_name(metadata.loc[device, "road_nl"]),
            "xy": to_flat_line(points[device], origin),
            "day": round(daily_means[device]),
            "r": round(group["counter_trips"].corr(group["strava_trips"]), 2),
            "c": monthly_index(group, "counter_trips", months),
            "s": monthly_index(group, "strava_trips", months),
        }
        for device, group in days.groupby("identifier_counter")
    ]
    return sorted(counters, key=lambda counter: -counter["day"]), months


def summarise_errors() -> dict[str, int]:
    """Summarises how well the counters are predicted.

    Returns:
        The mean relative error at the counters of the network and of a
        straight line, in percent, and the number of counters that the network
        approaches when it may not use what it learned there.
    """
    days = evaluation.test_predictions().set_index("counter")
    counted = days["counted"].groupby(level=0).mean()
    errors = days[["network", "line"]].sub(days["counted"], axis=0).abs()
    shares = errors.groupby(level=0).mean().div(counted, axis=0).mean()
    ratios = days["borrowed"].groupby(level=0).mean() / counted
    is_close = ratios.between(1 / CLOSE_FACTOR, CLOSE_FACTOR)
    return {
        "network_error_pct": round(100 * shares["network"]),
        "line_error_pct": round(100 * shares["line"]),
        "close_without_counter": int(is_close.sum()),
    }


def current_commit() -> str:
    """Returns the version of the code."""
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        check=True,
        text=True,
        cwd=SITE_DIR,
    ).stdout.strip()


def build_results(origin: list[float]) -> dict:
    """Runs the last steps of the analysis and collects the results.

    Args:
        origin: Origin of the coordinates on the page.

    Returns:
        The content of site/data.json.
    """
    region, municipalities = loading_datasets.loading_brussels_shape()
    paths = loading_datasets.loading_separated_bike_infrastructure()
    selected, members, _ = strokes.busiest_strokes(
        strokes.load_edges_without_path()
    )
    volumes = strokes.predict_daily_volumes(
        members, config.COMPARABLE_MODEL_FILES
    )
    dates = volumes.index.unique("date")
    streets = build_streets(selected, volumes, municipalities, origin)
    counters, months = build_counters(origin)
    labels = match_labels(selected)
    types = pd.Series({index: label["type"] for index, label in labels.items()})
    length_km = (selected.length / 1000).groupby(types).sum()
    path_parts = paths.geometry.simplify(LINE_TOLERANCE_M).explode()
    return {
        "streets": streets,
        "counters": counters,
        "region": to_rings(region.geometry.iloc[0], origin),
        "municipalities": [
            {
                "fr": row.NAME_FRE,
                "nl": row.NAME_DUT,
                "rings": to_rings(row.geometry, origin),
            }
            for row in municipalities.itertuples()
        ],
        "network": [to_flat_line(line, origin) for line in path_parts],
        "photos": build_photos(selected, paths),
        "meta": {
            "from": str(dates.min().date()),
            "to": str(dates.max().date()),
            "months": [str(months[0]), str(months[-1])],
            "km_missing": round(length_km["missing"], 1),
            "km_independent": round(length_km["independent"], 1),
            "km_infra": round(strokes.network_length_km(paths)),
            **summarise_errors(),
            "exported": str(datetime.date.today()),
            "commit": current_commit(),
            "model": config.MODEL_FILE.name,
        },
    }


def check_results(
    results: dict, region: shapely.Geometry, origin: list[float]
) -> None:
    """Stops the build when results are incomplete or implausible.

    Args:
        results: Output of `build_results`.
        region: Outline of the region.
        origin: Origin of the coordinates on the page.

    Raises:
        ValueError: A check failed.
    """
    problems = []
    if len(results["streets"]) != config.STROKE_COUNT:
        problems.append(f"{len(results['streets'])} streets")
    if len(results["counters"]) != config.COUNTER_COUNT:
        problems.append(f"{len(results['counters'])} counters")
    zone = region.buffer(50)
    for street in results["streets"]:
        if not street["est"] > street["strava"] > 0:
            problems.append(f"volumes of street {street['id']}")
        line = np.reshape(street["line"], (-1, 2)) + origin
        if not zone.contains(shapely.LineString(line)):
            problems.append(f"location of street {street['id']}")
        if street["id"] == STORY_STREET_ID and not (
            street["low"] <= results["counters"][0]["day"] <= street["high"]
        ):
            problems.append("the text about the busiest counter")
    for counter in results["counters"]:
        if not zone.contains(shapely.Point(np.add(counter["xy"], origin))):
            problems.append(f"location of counter {counter['id']}")
    for photo in results["photos"]:
        if photo["group"] not in PHOTO_GROUPS or not photo["busy"]:
            problems.append(f"group or line of photo {photo['street']}")
    # `allow_nan` makes missing numbers fail here instead of on the page.
    leak = FORBIDDEN.search(json.dumps(results, allow_nan=False))
    if leak:
        problems.append(f"segment-level field {leak[0]}")
    if problems:
        raise ValueError("The results are not complete: " + "; ".join(problems))


def to_json(value: object) -> str:
    """Writes compact JSON that is safe inside a script element."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c")


def fill_template(results: dict, basemap: dict) -> str:
    """Combines the template, styles, script and data into one page.

    Args:
        results: Content of site/data.json.
        basemap: Content of site/basemap.json.

    Returns:
        The page, which needs no other files.

    Raises:
        ValueError: The template does not have exactly one of each slot.
    """

    def embed_font(match: re.Match) -> str:
        content = (SITE_DIR / "fonts" / match[1]).read_bytes()
        encoded = base64.b64encode(content).decode()
        return f"url(data:font/woff2;base64,{encoded})"

    def embed_photo(street_id: int) -> str:
        content = (SITE_DIR / "photos" / f"{street_id}.jpg").read_bytes()
        return f"data:image/jpeg;base64,{base64.b64encode(content).decode()}"

    style = (SITE_DIR / "style.css").read_text(encoding="utf-8")
    slots = {
        "STYLE": re.sub(r"url\(fonts/([\w.-]+)\)", embed_font, style),
        "SCRIPT": (SITE_DIR / "page.js").read_text(encoding="utf-8"),
        "RESULTS": to_json(results),
        "BASEMAP": to_json(basemap),
        "PHOTOS": to_json(
            {
                photo["street"]: embed_photo(photo["street"])
                for photo in results.get("photos", [])
            }
        ),
    }
    page = (SITE_DIR / "template.html").read_text(encoding="utf-8")
    for name in slots:
        if page.count(f"/*{name}*/") != 1:
            raise ValueError(f"The template needs exactly one /*{name}*/.")
    return re.sub(r"/\*([A-Z]+)\*/", lambda match: slots[match[1]], page)


def main() -> None:
    """Builds the results file and the page."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--page-only",
        action="store_true",
        help="keep the results and only rebuild the page",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    basemap = json.loads((SITE_DIR / "basemap.json").read_text("utf-8"))
    origin = basemap["origin"]
    if not args.page_only:
        results = build_results(origin)
        region, _ = loading_datasets.loading_brussels_shape()
        check_results(results, region.geometry.iloc[0], origin)
        DATA_FILE.write_text(to_json(results), encoding="utf-8")
    results = json.loads(DATA_FILE.read_text("utf-8"))
    PAGE_FILE.write_text(fill_template(results, basemap), encoding="utf-8")
    logging.info("%s: %d kB", PAGE_FILE, PAGE_FILE.stat().st_size // 1000)


if __name__ == "__main__":
    main()
