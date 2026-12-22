"""Assigns each Strava segment to the region of a counter.

Usage:
    uv run python scripts/preprocessing/assign_counter_regions.py
"""

import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from src import config
from src import loading_datasets


def load_counter_regions() -> gpd.GeoSeries:
    """Loads the Voronoi region of each counter, in the order of the table."""
    counters = loading_datasets.loading_bike_counters()
    vertices = np.load(
        config.DATA_DIR / "brussels" / "voronoi_vertices_counterbased.npy"
    )
    return gpd.GeoSeries(
        [
            shapely.Polygon(vertices[json.loads(region)])
            for region in counters["voronoi_region"]
        ],
        crs=config.LAMBERT_72,
    )


def assign_regions(
    edges: gpd.GeoDataFrame, regions: gpd.GeoSeries
) -> pd.DataFrame:
    """Finds the region of each segment.

    Args:
        edges: Strava segments.
        regions: Region of each counter.

    Returns:
        The segments that lie in a region, with the position of that region. A
        segment on a border gets the last of its regions.
    """
    region_index, edge_index = edges.sindex.query(
        regions, predicate="intersects"
    )
    pairs = pd.DataFrame(
        {
            "edge_uid": edges["edgeUID"].to_numpy()[edge_index],
            "counter_region_index": region_index,
        }
    )
    return pairs.groupby("edge_uid", as_index=False).max()


def main() -> None:
    """Assigns the segments and writes the table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    edges = loading_datasets.load_strava_edges()
    assigned = assign_regions(edges, load_counter_regions())
    assigned.to_parquet(config.EDGE_REGIONS_FILE, index=False)
    logging.info("%d of %d segments assigned", len(assigned), len(edges))


if __name__ == "__main__":
    main()
