"""Loads the geographic source data, in Lambert 72."""

import pathlib

import geopandas as gpd
import pandas as pd

from src import config


def _read_wkt_table(path: pathlib.Path) -> gpd.GeoDataFrame:
    """Reads a CSV file whose `geom` column holds Lambert 72 geometry."""
    table = pd.read_csv(path, low_memory=False)
    return gpd.GeoDataFrame(
        table,
        geometry=gpd.GeoSeries.from_wkt(table["geom"]),
        crs=config.LAMBERT_72,
    )


def loading_bike_counters(original: bool = False) -> gpd.GeoDataFrame:
    """Loads the automatic counters.

    Args:
        original: Load the metadata as published by Brussels Mobility, instead
            of the table with matched Strava segments and Voronoi regions.

    Returns:
        One row per counter.
    """
    if original:
        path = config.COUNTERS_DIR / "raw" / "_counters_metadata.csv"
    else:
        path = config.COUNTERS_DIR / "counters_with_closestedge_v3.csv"
    return _read_wkt_table(path)


def loading_brussels_shape() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Loads the outlines of the region and of its municipalities."""
    folder = config.DATA_DIR / "brussels"
    region = gpd.read_file(folder / "UrbAdm_REGION.shp")
    municipalities = gpd.read_file(folder / "UrbAdm_MUNICIPALITY.shp")
    return (
        region.to_crs(config.LAMBERT_72),
        municipalities.to_crs(config.LAMBERT_72),
    )


def loading_brussels_cycling_network() -> gpd.GeoDataFrame:
    """Loads all cycling infrastructure, separated from traffic or not."""
    return _read_wkt_table(config.INFRASTRUCTURE_DIR / "infra_lambert72.csv")


def loading_separated_bike_infrastructure(
    path: pathlib.Path = config.SEPARATED_PATHS_FILE,
) -> gpd.GeoDataFrame:
    """Loads the paths that are separated from motor traffic.

    Args:
        path: File to read, for example an earlier version of the selection.

    Returns:
        One row per path.
    """
    return _read_wkt_table(path)


def load_strava_edges() -> gpd.GeoDataFrame:
    """Loads the geometry of all Strava segments."""
    return gpd.read_file(config.EDGES_FILE).to_crs(config.LAMBERT_72)
