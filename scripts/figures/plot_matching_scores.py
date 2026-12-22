"""Draws how well the matched segments cover the paths, per cell (Figure 8).

Usage:
    uv run python scripts/figures/plot_matching_scores.py
"""

import geopandas as gpd
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src import matching
from src import plotting_utilities

GOOD, BAD, NEW = "#FDE725", "#7B5A94", "#D9743A"
MIN_SCORE = 0.95


def load_grid() -> gpd.GeoDataFrame:
    """Loads the scores that match_strava_infrastructure.py wrote."""
    path = config.EDGE_LABELS_FILE.with_name("infrastructure_grid.csv")
    grid = pd.read_csv(path)
    return gpd.GeoDataFrame(
        grid,
        geometry=gpd.GeoSeries.from_wkt(grid["geometry"]),
        crs=config.LAMBERT_72,
    )


def plot_cells(
    ax: plt.Axes, grid: gpd.GeoDataFrame, colors: np.ndarray
) -> None:
    """Fills the cells with paths, and draws the others empty."""
    has_paths = grid["infrastructure"]
    style = {"edgecolor": "black", "linewidth": 0.2, "ax": ax}
    grid[~has_paths].plot(facecolor="white", **style)
    grid[has_paths].plot(facecolor=colors[has_paths], **style)
    plotting_utilities.strip_axes(ax)


def main() -> None:
    """Draws the first scores and the cells improved in each round."""
    grid = load_grid()
    figure = plt.figure(figsize=(6.7, 4.5), dpi=300, constrained_layout=True)
    top, bottom = figure.subfigures(2, 1, height_ratios=[3, 2])
    is_good = (grid["f1_score"] >= MIN_SCORE).to_numpy()
    plot_cells(top.subplots(), grid, np.where(is_good, GOOD, BAD))
    for ax, sigma_m in zip(
        bottom.subplots(2, 8).flat, matching.SIGMAS_M, strict=True
    ):
        is_new = ((grid["sigma_m"] == sigma_m) & ~is_good).to_numpy()
        plot_cells(
            ax, grid, np.select([is_new, is_good], [NEW, GOOD], default=BAD)
        )
        is_good |= is_new
        ax.set_title(rf"$\sigma = {sigma_m}$", fontsize=7, pad=2)
    figure.savefig(
        config.FIGURES_DIR / "main" / "figure_8_edge_infra_matching.pdf"
    )


if __name__ == "__main__":
    main()
