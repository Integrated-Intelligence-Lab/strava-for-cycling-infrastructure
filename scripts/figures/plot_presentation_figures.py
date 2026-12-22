"""Draws the figures of the presentation, with Dutch labels.

Usage:
    uv run python scripts/figures/plot_presentation_figures.py

Streets, volumes and lengths come from site/data.json, which
scripts/export_site_data.py writes. The figures and the website therefore
always show the same results.
"""

import functools
import json
import pathlib

import geopandas as gpd
from matplotlib import colors
from matplotlib import lines
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib_scalebar import scalebar
import numpy as np
import pandas as pd
import shapely

from src import config
from src import loading_datasets
from src import plotting_utilities
from src import strokes

SITE_DIR = pathlib.Path(__file__).resolve().parents[2] / "site"
OUTPUT_DIR = config.FIGURES_DIR / "presentation"

# Colours of the VUB template.
BLUE = "#00339F"
ORANGE = "#FF6600"
TEAL = "#0F9385"
PLUM = "#A3336B"
TYPE_COLORS = {
    "missing": ORANGE,
    "independent": BLUE,
    "beside": TEAL,
    "doubt": PLUM,
}
PATH_GREY = "#B4B4B4"
LIGHT_GREY = "#E3E3E3"
MID_GREY = "#7A7A7A"
TEXT_GREY = "#4D4D4D"
SEPARATED_GREY = "#3B3B3B"
OTHER_GREEN = "#2E9E5B"

# Types of Brussels Mobility that do not count as separated.
NOT_SEPARATED_TYPES = ("Gemarkeerd fietspad", "Fietsbusstrook", "Fietsstraat")

ZOOM_STREETS = (39, 14, 83, 86, 94, 52, 77, 87, 91)
ZOOM_MARGIN_M = 450
DEFAULT_OFFSET = (8, 8)
# Offsets of the labels in points, where the default would overlap.
ZOOM_OFFSETS = {
    91: (10, 4),
    39: (-34, 14),
    14: (-6, 26),
    83: (30, 18),
    52: (34, 2),
    77: (26, -14),
    86: (16, 6),
    87: (18, -6),
    94: (14, -2),
}
MAP_OFFSETS = {
    **dict.fromkeys((3, 67, 8, 41, 94, 89, 123, 86, 39), (-8, 8)),
    **dict.fromkeys((76, 87, 52), (8, -8)),
    77: (12, -12),
    83: (12, 12),
}


def format_number(value: float, _: int | None = None) -> str:
    """Formats a number the Dutch way, with a point between thousands."""
    return f"{value:,.0f}".replace(",", ".")


def load_results() -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict]:
    """Loads the results behind the website.

    Returns:
        The streets with their estimates, the counters, and the totals.
    """
    with open(SITE_DIR / "data.json", encoding="utf-8") as file:
        results = json.load(file)
    with open(SITE_DIR / "basemap.json", encoding="utf-8") as file:
        origin = json.load(file)["origin"]
    streets = pd.DataFrame(results["streets"]).set_index("id")
    streets = gpd.GeoDataFrame(
        streets,
        geometry=[
            shapely.LineString(np.reshape(line, (-1, 2)) + origin)
            for line in streets["line"]
        ],
        crs=config.LAMBERT_72,
    )
    return streets, pd.DataFrame(results["counters"]), results["meta"]


def annotate_streets(
    ax: plt.Axes,
    streets: gpd.GeoDataFrame,
    offsets: dict[int, tuple[float, float]],
    fontsize: float,
) -> None:
    """Writes the number of each street next to its line."""
    for number, line in streets.geometry.items():
        ax.annotate(
            number,
            xy=np.mean(line.coords, axis=0),
            xytext=offsets.get(number, DEFAULT_OFFSET),
            textcoords="offset points",
            fontsize=fontsize,
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.4,
                "color": "black",
                "shrinkA": 2,
                "shrinkB": 0,
            },
        )


def line_handle(color: str, width: float, label: str) -> lines.Line2D:
    """Creates a legend entry for a line."""
    return lines.Line2D([], [], color=color, lw=width, label=label)


def _draw_segments(
    ax: plt.Axes, candidates: gpd.GeoDataFrame, window: shapely.Polygon
) -> None:
    """Colours the busiest segments by their trips and adds the scale."""
    trips = candidates["strava_trips"]
    norm = colors.LogNorm(vmin=max(trips.min(), 1), vmax=trips.max())
    candidates[candidates.intersects(window)].sort_values("strava_trips").plot(
        ax=ax,
        column="strava_trips",
        cmap="viridis_r",
        norm=norm,
        linewidth=1.6,
        zorder=2,
    )
    bar = ax.figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap="viridis_r"),
        ax=ax,
        location="bottom",
        fraction=0.05,
        pad=0.02,
        aspect=30,
    )
    ticks = [
        tick
        for tick in (5_000, 10_000, 20_000, 40_000)
        if norm.vmin <= tick <= norm.vmax
    ]
    bar.set_ticks(ticks, labels=[format_number(tick) for tick in ticks])
    bar.minorticks_off()
    bar.set_label("Strava-ritten per straatsegment (2024)", fontsize=7)
    bar.ax.tick_params(labelsize=6.5)
    ax.set_title(
        "a. Drukste straatsegmenten\nzonder afgescheiden fietspad", loc="left"
    )


def _draw_locator(
    ax: plt.Axes, region: gpd.GeoDataFrame, window: shapely.Polygon
) -> None:
    """Shows in a corner which part of Brussels is drawn."""
    inset = ax.inset_axes([0.0, 0.70, 0.30, 0.30])
    region.plot(ax=inset, color="white", edgecolor="black", linewidth=0.4)
    gpd.GeoSeries([window], crs=region.crs).boundary.plot(
        ax=inset, color=ORANGE, linewidth=1.0
    )
    inset.set(xticks=[], yticks=[])
    inset.spines[:].set(linewidth=0.5, color=MID_GREY)


def _draw_strokes(
    ax: plt.Axes,
    streets: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    selected: pd.Index,
    window: shapely.Polygon,
) -> None:
    """Draws the strokes that are long enough and highlights the selection."""
    is_long = candidates["length"] > config.MIN_STROKE_LENGTH_M
    others = candidates[is_long & ~candidates.index.isin(selected)]
    others[others.intersects(window)].plot(
        ax=ax, color=MID_GREY, linewidth=1.2, zorder=2
    )
    visible = streets[streets.intersects(window)]
    visible.plot(ax=ax, color=BLUE, linewidth=2.6, zorder=3)
    annotate_streets(ax, visible, ZOOM_OFFSETS, fontsize=7)
    ax.add_artist(
        scalebar.ScaleBar(
            1,
            location="upper right",
            length_fraction=0.25,
            box_alpha=0.7,
            font_properties={"size": 6},
        )
    )
    ax.set_title(
        "b. Samengevoegd tot assen (≥ 250 m):\nde 30 drukste", loc="left"
    )
    ax.legend(
        handles=[
            line_handle(BLUE, 2.6, "Top 30 drukste assen"),
            line_handle(MID_GREY, 1.2, "Andere assen ≥ 250 m"),
            line_handle(PATH_GREY, 1.6, "Bestaand afgescheiden fietspad"),
        ],
        loc="lower left",
        frameon=True,
        framealpha=0.9,
        edgecolor="none",
        fontsize=6.5,
    )


def plot_edges_to_strokes(
    region: gpd.GeoDataFrame,
    paths: gpd.GeoDataFrame,
    streets: gpd.GeoDataFrame,
) -> plt.Figure:
    """Shows how busy segments become streets, for a part of the city."""
    edges = strokes.load_edges_without_path()
    selected, _, candidates = strokes.busiest_strokes(edges)
    busiest = edges.nlargest(candidates.attrs["edge_count"], "strava_trips")

    min_x, min_y, max_x, max_y = streets.loc[list(ZOOM_STREETS)].total_bounds
    center_x, center_y = (min_x + max_x) / 2, (min_y + max_y) / 2
    half = max(max_x - min_x, max_y - min_y) / 2 + ZOOM_MARGIN_M
    window = shapely.box(
        center_x - half, center_y - half, center_x + half, center_y + half
    )

    figure, axes = plt.subplots(
        1, 2, figsize=(7.2, 4.3), constrained_layout=True
    )
    for ax in axes:
        for table, color, width in (
            (edges, LIGHT_GREY, 0.5),
            (paths, PATH_GREY, 1.6),
        ):
            table[table.intersects(window)].plot(
                ax=ax,
                color=color,
                linewidth=width,
                zorder=0 if color == LIGHT_GREY else 1,
            )
        ax.set(
            xlim=(center_x - half, center_x + half),
            ylim=(center_y - half, center_y + half),
        )
        plotting_utilities.strip_axes(ax)
        ax.add_patch(
            patches.Rectangle(
                (0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=0.6
            )
        )
    _draw_segments(axes[0], busiest, window)
    _draw_locator(axes[0], region, window)
    _draw_strokes(axes[1], streets, candidates, selected.index, window)
    return figure


def plot_street_types(
    region: gpd.GeoDataFrame,
    paths: gpd.GeoDataFrame,
    streets: gpd.GeoDataFrame,
    totals: dict,
) -> plt.Figure:
    """Shows the type of each street."""
    figure, ax = plt.subplots(figsize=(6.0, 5.6), constrained_layout=True)
    region.boundary.plot(ax=ax, color="black", linewidth=0.6, alpha=0.7)
    paths.plot(ax=ax, color=PATH_GREY, linewidth=0.6, zorder=0)
    handles = []
    for street_type, name, length_km, zorder in (
        ("missing", "Ontbrekende schakels", totals["km_missing"], 3),
        (
            "independent",
            "Zelfstandige drukke assen",
            totals["km_independent"],
            2,
        ),
        ("beside", "Fietspad ernaast", totals["km_beside"], 3),
        ("doubt", "Twijfelgevallen", totals["km_doubt"], 3),
    ):
        group = streets[streets["type"] == street_type]
        color = TYPE_COLORS[street_type]
        group.plot(ax=ax, color=color, linewidth=2.4, zorder=zorder)
        length = f"{length_km:.1f}".replace(".", ",")
        handles.append(
            line_handle(color, 2.4, f"{name} ({len(group)} assen, {length} km)")
        )
    handles.append(
        line_handle(
            PATH_GREY, 1.2, "Bestaande afgescheiden fietsinfrastructuur"
        )
    )
    annotate_streets(ax, streets, MAP_OFFSETS, fontsize=6.5)
    plotting_utilities.strip_axes(ax)
    ax.add_artist(
        scalebar.ScaleBar(
            1,
            location="lower right",
            length_fraction=0.2,
            font_properties={"size": 7},
        )
    )
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.5)
    return figure


def plot_street_volumes(
    streets: gpd.GeoDataFrame, counters: pd.DataFrame
) -> plt.Figure:
    """Ranks the streets by estimated cyclists and compares the counters."""
    ranked = streets.sort_values("est", ascending=False)
    figure, ax = plt.subplots(figsize=(12.3, 3.85), constrained_layout=True)
    positions = np.arange(len(ranked))
    ax.bar(
        positions,
        ranked["est"],
        width=0.64,
        color=ranked["type"].map(TYPE_COLORS),
        zorder=2,
    )
    for value, name in (
        (counters["day"].max(), "Drukste teller"),
        (counters["day"].median(), f"Mediaan van de {len(counters)} tellers"),
    ):
        ax.axhline(
            value,
            color=TEXT_GREY,
            linewidth=1.1,
            linestyle=(0, (4, 3)),
            zorder=3,
        )
        ax.text(
            len(ranked) - 0.4,
            value + 120,
            f"{name} ({format_number(round(value, -1))})",
            ha="right",
            va="bottom",
            fontsize=11,
            color=TEXT_GREY,
        )
    highest = ranked["est"].iloc[0]
    ax.text(
        0,
        highest + 120,
        format_number(round(highest, -2)),
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color="#262626",
    )
    _style_volume_axes(ax, ranked)
    return figure


def _style_volume_axes(ax: plt.Axes, ranked: gpd.GeoDataFrame) -> None:
    """Sets the axes, grid and legend of the volume chart."""
    ax.set_xticks(range(len(ranked)), ranked.index.astype(str), fontsize=11)
    ax.set(xlim=(-0.6, len(ranked) - 0.4), ylim=(0, ranked["est"].max() * 1.12))
    ax.set_xlabel("As (nummer op de kaart)", fontsize=11, color=TEXT_GREY)
    ax.set_ylabel("Fietsers per werkdag", fontsize=11, color=TEXT_GREY)
    ax.yaxis.set_major_formatter(format_number)
    ax.tick_params(axis="y", labelsize=11, length=0, colors=TEXT_GREY)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BFBFBF")
    ax.legend(
        handles=[
            patches.Patch(color=ORANGE, label="Ontbrekende schakel"),
            patches.Patch(color=BLUE, label="Zelfstandige drukke as"),
            patches.Patch(color=TEAL, label="Fietspad ernaast"),
            patches.Patch(color=PLUM, label="Twijfelgeval"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        frameon=False,
        fontsize=11,
        handlelength=1.2,
        handleheight=1.0,
    )


def plot_path_definition(
    region: gpd.GeoDataFrame, paths: gpd.GeoDataFrame
) -> plt.Figure:
    """Compares the definition of a separated path with a broader one."""
    network = loading_datasets.loading_brussels_cycling_network().clip(region)
    others = network[network["type_nl"].isin(NOT_SEPARATED_TYPES)]
    figure, axes = plt.subplots(
        1, 2, figsize=(7.2, 4.2), constrained_layout=True
    )
    for ax, title in zip(
        axes,
        ("a. Gebruikt: enkel afgescheiden", "b. Mogelijk: alle fietspaden"),
        strict=True,
    ):
        region.boundary.plot(ax=ax, color=MID_GREY, linewidth=0.6)
        paths.plot(ax=ax, color=SEPARATED_GREY, linewidth=0.9, zorder=2)
        plotting_utilities.strip_axes(ax)
        ax.set_title(title, loc="left", fontsize=10)
    others.plot(ax=axes[1], color=OTHER_GREEN, linewidth=0.9, zorder=3)
    figure.legend(
        handles=[
            line_handle(SEPARATED_GREY, 2, "Afgescheiden fietsinfrastructuur"),
            line_handle(
                OTHER_GREEN,
                2,
                "Geschilderd fietspad, fietsbusstrook, fietsstraat",
            ),
        ],
        loc="outside lower center",
        ncol=1,
        frameon=False,
        fontsize=9,
    )
    return figure


def main() -> None:
    """Draws all figures."""
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9}
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    region, _ = loading_datasets.loading_brussels_shape()
    paths = loading_datasets.loading_separated_bike_infrastructure()
    streets, counters, totals = load_results()
    save = functools.partial(plt.Figure.savefig, dpi=300, facecolor="white")
    save(
        plot_edges_to_strokes(region, paths, streets),
        OUTPUT_DIR / "fig_p1_edges_to_strokes.png",
    )
    save(
        plot_street_types(region, paths, streets, totals),
        OUTPUT_DIR / "fig_p2_stroke_types.png",
    )
    save(
        plot_street_volumes(streets, counters),
        OUTPUT_DIR / "fig_p3_stroke_volumes.png",
    )
    save(
        plot_path_definition(region, paths),
        OUTPUT_DIR / "fig_p4_infra_definition.png",
        bbox_inches="tight",
        pad_inches=0.08,
    )


if __name__ == "__main__":
    main()
