"""Divides Brussels into the regions closest to each counter.

Usage:
    uv run python scripts/preprocessing/build_counter_regions.py

Writes the vertices of the Voronoi regions, stores the regions with the
counters and draws the map of Figure 1.
"""

import geopandas as gpd
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy import spatial

from src import config
from src import geospatial_utilities
from src import loading_datasets
from src import plotting_utilities

FIGURE_SIZE_CM = 6


def plot_regions(
    counters: gpd.GeoDataFrame,
    vertices: np.ndarray,
    region: gpd.GeoDataFrame,
) -> plt.Figure:
    """Draws the counters with their regions."""
    size = plotting_utilities.cm_to_inches(FIGURE_SIZE_CM)
    figure, ax = plt.subplots(figsize=(size, size), dpi=400)
    region.plot(ax=ax, color="lightgrey", edgecolor="black", linewidth=0.1)
    for corners in counters["voronoi_region"]:
        ax.fill(*vertices[corners].T, alpha=0.4, color="grey")
        outline = vertices[[*corners, corners[0]]]
        ax.plot(*outline.T, color="red", linewidth=0.5)
    counters.plot(ax=ax, color="blue", markersize=0.5)
    for counter in counters.itertuples():
        ax.annotate(
            counter.id,
            (counter.geometry.x, counter.geometry.y),
            fontsize=4,
            ha="right",
        )
    min_x, min_y, max_x, max_y = region.total_bounds
    ax.set(
        xlim=(min_x - 150, max_x + 150),
        ylim=(min_y - 150, max_y + 150),
        xticks=[],
        yticks=[],
    )
    plotting_utilities.set_spines_width(ax, 0.1)
    return figure


def main() -> None:
    """Builds the regions, stores them and draws the map."""
    path = config.COUNTERS_DIR / "counters_with_closestedge_v2.csv"
    counters = pd.read_csv(path)
    counters = gpd.GeoDataFrame(
        counters,
        geometry=gpd.GeoSeries.from_wkt(counters["geom"]),
        crs=config.LAMBERT_72,
    )
    diagram = spatial.Voronoi(counters.get_coordinates().to_numpy())
    regions, vertices = geospatial_utilities.voronoi_finite_polygons_2d(diagram)
    counters["voronoi_region"] = regions
    np.save(
        config.DATA_DIR / "brussels" / "voronoi_vertices_counterbased.npy",
        vertices,
    )
    counters.to_csv(
        config.COUNTERS_DIR / "counters_with_closestedge_v3.csv", index=False
    )
    region, _ = loading_datasets.loading_brussels_shape()
    plot_regions(counters, vertices, region).savefig(
        config.FIGURES_DIR
        / "main"
        / "figure_1_voronoi_regions_bike_counters.pdf",
        bbox_inches="tight",
    )


if __name__ == "__main__":
    main()
