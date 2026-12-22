"""Converts the geometry of the Strava segments to Lambert 72.

Usage:
    uv run python scripts/preprocessing/prepare_strava_edges.py
"""

import geopandas as gpd

from src import config


def main() -> None:
    """Writes the segments, which are the same in every Strava Metro file."""
    source = config.STRAVA_DIR / "2024" / "strava_edges_2024_s1.shp"
    edges = gpd.read_file(source).to_crs(config.LAMBERT_72)
    edges.to_file(config.EDGES_FILE)


if __name__ == "__main__":
    main()
