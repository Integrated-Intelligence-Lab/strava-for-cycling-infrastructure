"""Finds the Strava segments at the location of each counter.

Usage:
    uv run python scripts/matching/match_strava_counters.py

Writes the closest segment of each counter to counters_with_closestedge_v1.csv.
The locations of the counters are not exact, so all matches were checked by
hand. The result of that is counters_with_closestedge_v2.csv, which this script
only reads, to draw both together.
"""

import geopandas as gpd
from matplotlib import pyplot as plt
import pandas as pd

from src import config
from src import loading_datasets
from src import plotting_utilities

COLUMNS, ROWS = 9, 2
MARGIN_M = 60


def closest_edges(
    counters: gpd.GeoDataFrame, edges: gpd.GeoDataFrame
) -> list[int]:
    """Returns the identifier of the segment closest to each counter."""
    _, positions = edges.sindex.nearest(counters.geometry, return_all=False)
    return edges["edgeUID"].iloc[positions].tolist()


def plot_matches(
    checked: gpd.GeoDataFrame, edges: gpd.GeoDataFrame
) -> plt.Figure:
    """Draws each counter with its main and parallel segments."""
    by_id = edges.set_index("edgeUID").geometry
    figure, axes = plt.subplots(
        ROWS, COLUMNS, figsize=(6.7, 1.8), dpi=325, constrained_layout=True
    )
    for ax, (_, counter) in zip(axes.flat, checked.iterrows(), strict=True):
        main = [counter["edgeUID checked"]]
        parallel = counter[["Parallel edgeUID", "2nd Parallel edgeUID"]]
        for identifiers, color in (
            (main, "green"),
            (parallel.dropna(), "orange"),
        ):
            for identifier in identifiers:
                ax.plot(*by_id[int(identifier)].xy, color=color, linewidth=0.8)
        point = counter.geometry
        ax.plot(point.x, point.y, "o", color="black", markersize=2, alpha=0.5)
        ax.set(
            xlim=(point.x - MARGIN_M, point.x + MARGIN_M),
            ylim=(point.y - MARGIN_M, point.y + MARGIN_M),
            aspect="equal",
            xticks=[],
            yticks=[],
        )
        ax.set_title(counter["device_name"], fontsize=5, pad=2)
        plotting_utilities.set_spines_width(ax, 0.2)
    return figure


def main() -> None:
    """Writes the automatic matches and draws the checked ones."""
    edges = loading_datasets.load_strava_edges()
    counters = loading_datasets.loading_bike_counters(original=True)
    counters["edgeUID closest"] = closest_edges(counters, edges)
    counters.to_csv(
        config.COUNTERS_DIR / "counters_with_closestedge_v1.csv", index=False
    )

    checked = pd.read_csv(
        config.COUNTERS_DIR / "counters_with_closestedge_v2.csv"
    )
    checked = gpd.GeoDataFrame(
        checked,
        geometry=gpd.GeoSeries.from_wkt(checked["geom"]),
        crs=config.LAMBERT_72,
    )
    plot_matches(checked, edges).savefig(
        config.FIGURES_DIR / "bike_counters_with_verified_edges_v2.pdf"
    )


if __name__ == "__main__":
    main()
