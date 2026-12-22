"""Selects the cycling paths in Brussels that are separated from traffic.

Usage:
    uv run python scripts/preprocessing/select_separated_paths.py
"""

import json
import logging

import geopandas as gpd

from src import config
from src import loading_datasets


def select_paths(
    network: gpd.GeoDataFrame, region: gpd.GeoDataFrame, types: list[str]
) -> gpd.GeoDataFrame:
    """Selects the paths of the given types and cuts them at the border.

    Paths often continue outside Brussels. The part inside the region counts.

    Args:
        network: All cycling infrastructure.
        region: Outline of the region.
        types: Dutch names of the types to keep.

    Returns:
        The selected paths, without the parts outside the region.
    """
    paths = network[network["type_nl"].isin(types)]
    inside = paths.intersection(region.geometry.iloc[0])
    paths = paths.set_geometry(inside)
    return paths[paths.length > 0]


def main() -> None:
    """Selects the paths and writes them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    folder = config.INFRASTRUCTURE_DIR
    with open(folder / "separated_infra_type.json", encoding="utf-8") as file:
        types = json.load(file)["Nl"]
    with open(
        folder / "infra_nl_eng_translation.json", encoding="utf-8"
    ) as file:
        english_names = json.load(file)

    region, _ = loading_datasets.loading_brussels_shape()
    network = loading_datasets.loading_brussels_cycling_network()
    paths = select_paths(network, region, types)
    paths = paths.assign(
        type_eng=paths["type_nl"].map(english_names),
        geom=paths.geometry.to_wkt(rounding_precision=-1),
    )
    paths.drop(columns="geometry").to_csv(
        config.SEPARATED_PATHS_FILE, index=False
    )
    logging.info(
        "%d paths, %.1f km", len(paths), paths.geometry.length.sum() / 1000
    )


if __name__ == "__main__":
    main()
