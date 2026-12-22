"""Labels the Strava segments that run along a separated path.

Usage:
    uv run python scripts/matching/match_strava_infrastructure.py

Matches the whole region with one group of settings, refines the cells where
that works less well, and applies the corrections in corrections.json. Writes
the labels, the scores per cell and the segments without a separated path.
"""

import argparse
import concurrent.futures
import functools
import json
import logging
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd

from src import config
from src import loading_datasets
from src import matching

CORRECTIONS_FILE = pathlib.Path(__file__).with_name("corrections.json")
GLOBAL_SIGMA_M = 4
SETTINGS_PER_SIGMA = 40
MIN_SCORE = 0.95


def refine_grid(
    grid: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    paths: gpd.GeoDataFrame,
) -> dict[int, matching.CellResult]:
    """Matches the cells with a low score again, each with its own settings.

    Args:
        grid: Cells with their first scores.
        edges: Strava segments.
        paths: Separated paths.

    Returns:
        The new match for each cell that could be improved.
    """
    needs_work = grid[grid["infrastructure"] & ~(grid["f1_score"] >= MIN_SCORE)]
    cells = [
        matching.cut_cell(geometry, edges, paths)
        for geometry in needs_work.geometry
    ]
    refine = functools.partial(
        matching.refine_cell,
        settings_per_sigma={
            sigma_m: matching.load_ranked_settings(sigma_m)[:SETTINGS_PER_SIGMA]
            for sigma_m in matching.SIGMAS_M
        },
        min_score=MIN_SCORE,
    )
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = executor.map(refine, cells)
        return {
            index: result
            for index, result in zip(needs_work.index, results, strict=True)
            if result is not None
        }


def label_edges(
    edges: gpd.GeoDataFrame, paths: gpd.GeoDataFrame, region: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Labels all segments automatically.

    Args:
        edges: Strava segments.
        paths: Separated paths.
        region: Outline of the region.

    Returns:
        The labels per segment and the scores per cell.
    """
    settings = matching.load_ranked_settings(GLOBAL_SIGMA_M)[0]
    matched = matching.match_edges(edges.geometry, paths.geometry, settings)
    logging.info("%d segments matched with %s", matched.sum(), settings)

    grid = matching.make_grid(region, paths)
    grid = grid.join(
        matching.score_grid(grid, edges, matched, paths, GLOBAL_SIGMA_M)
    )
    refined = refine_grid(grid, edges, paths)
    logging.info(
        "%d of %d cells with paths needed other settings",
        len(refined),
        grid["infrastructure"].sum(),
    )

    has_path = pd.Series(matched, index=edges.index)
    grid["sigma_m"] = np.where(grid["f1_score"] >= MIN_SCORE, 4, np.nan)
    for index, result in refined.items():
        has_path.loc[result.edge_index] = True
        grid.loc[index, "sigma_m"] = result.sigma_m
        grid.loc[index, [f"refined_{name}" for name in result.scores]] = list(
            result.scores.values()
        )
    labels = pd.DataFrame(
        {
            "edge_uid": edges["edgeUID"],
            "matched_globally": matched,
            "has_separated_path": has_path,
        }
    )
    return labels, grid


def apply_manual_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Applies the corrections that were made by hand.

    Args:
        labels: Automatic labels.

    Returns:
        A copy with the corrected `has_separated_path`.

    Raises:
        ValueError: A corrected segment does not exist.
    """
    corrections = json.loads(CORRECTIONS_FILE.read_text("utf-8"))
    groups = [
        (place["treated_as"], place["segments"])
        for place in corrections["flagged_places"]
        if "segments" in place
    ]
    groups.extend(corrections["matching_fixes"].items())
    labels = labels.copy()
    for treated_as, segments in groups:
        is_listed = labels["edge_uid"].isin(segments)
        if is_listed.sum() != len(segments):
            raise ValueError(f"Unknown segments in {CORRECTIONS_FILE.name}.")
        labels.loc[is_listed, "has_separated_path"] = treated_as == "separated"
    return labels


def main() -> None:
    """Matches the segments and writes the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--paths",
        type=pathlib.Path,
        default=config.SEPARATED_PATHS_FILE,
        help="file with the separated paths",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="folder for all results, instead of the usual places",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    edges = loading_datasets.load_strava_edges()
    paths = loading_datasets.loading_separated_bike_infrastructure(args.paths)
    region, _ = loading_datasets.loading_brussels_shape()

    labels, grid = label_edges(edges, paths, region)
    labels = apply_manual_labels(labels)

    labels_file = config.EDGE_LABELS_FILE
    selection_file = config.EDGES_WITHOUT_PATH_FILE
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        labels_file = args.output / labels_file.name
        selection_file = args.output / selection_file.name
    labels.to_parquet(labels_file, index=False)
    grid.to_csv(labels_file.with_name("infrastructure_grid.csv"), index=False)

    without_path = edges[~labels["has_separated_path"].to_numpy()]
    without_path = without_path.rename(columns={"edgeUID": "edge_uid"})
    inside = without_path.within(region.geometry.iloc[0])
    without_path[inside][["edge_uid", "osmId", "geometry"]].to_parquet(
        selection_file, index=False
    )
    logging.info(
        "%d segments have a separated path, %d in the region do not",
        labels["has_separated_path"].sum(),
        inside.sum(),
    )


if __name__ == "__main__":
    main()
