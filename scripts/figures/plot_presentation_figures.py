"""
Figures for the presentation to the Brussels regional cycling commission
(Gewestelijke Fietscommissie, 19/11/2026). Labels are in Dutch.

Produces in RESULTS_PATH/figures/presentation/:
    fig_p1_edges_to_strokes.png  - zoom: Strava edges without separated
                                   infrastructure -> strokes >= 250 m -> top 30
    fig_p2_stroke_types.png      - the 30 high-traffic strokes split into
                                   missing links and independent high-traffic links
    fig_p3_stroke_volumes.png    - predicted cyclists per weekday on the 30 strokes
                                   (trained multi-head network) vs the 18 counters
    fig_p4_infra_definition.png  - the 'separated' definition used vs a broader one
                                   that also counts painted lanes, bus lanes, cycle streets

The top-30 strokes are rebuilt exactly as in
scripts/notebooks/extrapolating_strava.ipynb and checked against the
published stroke ids and lengths.
"""
import json
import os

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dotenv import load_dotenv
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from shapely.geometry import box
from sklearn.preprocessing import StandardScaler

from src.aux_utilities import add_lags
from src.geospatial_utilities import top30_strokes_iterative
from src.loading_datasets import (loading_brussels_cycling_network, loading_brussels_shape,
                                  loading_separated_bike_infrastructure)
from src.network import MultiHeadNetwork, predict_multihead

load_dotenv()
DATA_PATH = os.getenv("DATA_PATH")
RESULTS_PATH = os.getenv("RESULTS_PATH")
OUT_DIR = f"{RESULTS_PATH}/figures/presentation"

# Deck colours (theme of the VUB / Mobilise template)
VUB_BLUE = "#00339F"
VUB_ORANGE = "#FF6600"
INFRA_GREY = "#B4B4B4"
LIGHT_GREY = "#E3E3E3"

# Cycling infrastructure types (Brussels Mobility) that the paper does NOT count as separated
NOT_SEPARATED_TYPES = ["Gemarkeerd fietspad", "Fietsbusstrook", "Fietsstraat"]
DEF_GREY = "#3B3B3B"
DEF_GREEN = "#2E9E5B"

# Published results (paper Fig. 6a and Section 3.1)
PUBLISHED_TOP30 = {3, 8, 14, 29, 31, 37, 39, 41, 42, 47, 52, 54, 67, 73, 76, 77, 79, 83,
                   86, 87, 88, 89, 91, 94, 96, 101, 106, 108, 123, 149}
MISSING_LINKS = [3, 8, 67, 108, 91, 86, 77, 87, 94, 39, 83, 52, 123, 29]
ZOOM_STROKES = [39, 14, 83, 86, 94, 52, 77, 87, 91]
# label offsets (points) for the crowded junction in the zoom panel
ZOOM_LABEL_OFFSETS = {91: (10, 4), 39: (-34, 14), 14: (-6, 26), 83: (30, 18), 52: (34, 2),
                      77: (26, -14), 86: (16, 6), 87: (18, -6), 94: (14, -2)}

# Best model of the sweep, as loaded in extrapolating_strava.ipynb (paper Section 2.4)
CHECKPOINT = f"{RESULTS_PATH}/model_checkpoints/FCNN_best_model_weights_sweep_11031850.pth"
BEST_PARAMS = dict(num_shared_layers=1, shared_width=48, num_head_layers=1, head_width=49)
SEQ_LEN = 7
STRAVA_COL = ["strava_trips_normalised"]
CONT_COLS = ["temp_avg", "precip_quantity", "wind_speed_10m"]
CYCLIC_COLS = ["month_sin", "month_cos", "wd_sin", "wd_cos", "year_normalised", "is_holiday", "any_rain"]
LAG_COLS = [f"strava_trips_normalised_t-{d}" for d in range(1, SEQ_LEN + 1)]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "savefig.dpi": 300,
})


def strip_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def label_offset(idx):
    """Same label offsets (in points) as the published Fig. 6a."""
    if idx in [3, 67, 8, 41, 94, 89, 123, 86, 39]:
        return (-8, 8)
    if idx in [76, 87, 52]:
        return (8, -8)
    if idx == 77:
        return (12, -12)
    if idx == 83:
        return (12, 12)
    return (8, 8)


def annotate_strokes(ax, strokes, fontsize=6.5, ids=None, offset_fn=label_offset):
    for idx, row in strokes.iterrows():
        if ids is not None and idx not in ids:
            continue
        x, y = row["geometry"].xy
        ax.annotate(
            idx,
            xy=(sum(x) / len(x), sum(y) / len(y)),
            xytext=offset_fn(idx),
            textcoords="offset points",
            fontsize=fontsize,
            arrowprops=dict(arrowstyle="-", lw=0.4, color="black", shrinkA=2, shrinkB=0),
        )


def load_inputs():
    brussels_region, _ = loading_brussels_shape()
    bike_infra_separated = loading_separated_bike_infrastructure()

    edges_no_infra = gpd.read_file(f"{DATA_PATH}/strava_edge_data/strava_edges_without_infrastructure.shp")
    strava_2024 = pd.read_csv(
        f"{DATA_PATH}/strava_edge_data/strava_edge_total_enhanced_2024.csv",
        usecols=["edge_uid", "strava_trips"],
    )
    counts_2024 = (strava_2024[strava_2024["edge_uid"].isin(edges_no_infra["edge_uid"])]
                   .groupby("edge_uid")[["strava_trips"]].sum().reset_index())
    edges_full = (edges_no_infra
                  .merge(counts_2024, on="edge_uid", how="left")
                  .fillna({"strava_trips": 0}))
    return brussels_region, bike_infra_separated, edges_full


def predict_stroke_daily_volumes(top30_edges):
    """
    Daily counter-equivalent volume per stroke in 2024 (median over the stroke's
    edges), reproducing cells 22-31 of extrapolating_strava.ipynb. The scaler is
    fitted on all 2024 edges as in the notebook; only the top-30 edges are predicted.
    """
    strava_2024 = pd.read_csv(
        f"{DATA_PATH}/strava_edge_data/strava_edge_total_enhanced_2024.csv",
        usecols=["edge_uid", "date", "counter_region_index"] + STRAVA_COL + CONT_COLS + CYCLIC_COLS,
    )
    scaler = StandardScaler().fit(strava_2024[CONT_COLS])
    edges = strava_2024[strava_2024["edge_uid"].isin(top30_edges["edge_uid"])]
    edges = add_lags(edges, SEQ_LEN)

    X = np.hstack([edges[LAG_COLS + STRAVA_COL + CYCLIC_COLS].to_numpy(dtype=np.float32),
                   scaler.transform(edges[CONT_COLS]).astype(np.float32)])
    model = MultiHeadNetwork(input_dim=X.shape[1], num_heads=18, activation=nn.SiLU(), **BEST_PARAMS)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    with open(f"{DATA_PATH}/bike_counters/_max_min_per_counter.json") as f:
        max_min_per_counter = json.load(f)
    edges = edges.assign(predicted=predict_multihead(model, X, edges["counter_region_index"].to_numpy() + 1,
                                                     max_min_per_counter))

    stroke_of_edge = top30_edges.set_index("edge_uid")["stroke_index"]
    edges["stroke_index"] = edges["edge_uid"].map(stroke_of_edge)
    return edges.groupby(["stroke_index", "date"])["predicted"].median().reset_index()


def counter_daily_volumes():
    """Daily counts of the 18 automated counters in 2024 (weekdays, cleaned, as used for training)."""
    counters = pd.read_csv(f"{DATA_PATH}/total_merged_dataset.csv", usecols=["date", "identifier_counter", "counter_trips"])
    counters["date"] = pd.to_datetime(counters["date"])
    return counters[counters["date"].dt.year == 2024]


def check_against_paper(top30_strokes, bike_infra_separated):
    ids = set(top30_strokes.index)
    assert ids == PUBLISHED_TOP30, f"Top-30 ids differ from the paper: {sorted(ids ^ PUBLISHED_TOP30)}"

    is_missing = top30_strokes.index.isin(MISSING_LINKS)
    km_missing = top30_strokes[is_missing].length.sum() / 1000
    km_independent = top30_strokes[~is_missing].length.sum() / 1000
    assert round(km_missing, 2) == 9.70, km_missing
    assert round(km_independent, 2) == 12.48, km_independent

    two_way = bike_infra_separated["type_nl"].isin(["Tweerichtingsfietspad", "Tweerichtings gedeeld voet/fietspad"])
    km_infra = (bike_infra_separated.length * two_way.map({True: 2, False: 1})).sum() / 1000
    print(f"missing links: {is_missing.sum()} strokes, {km_missing:.2f} km ({100 * km_missing / km_infra:.2f} %)")
    print(f"independent:   {(~is_missing).sum()} strokes, {km_independent:.2f} km ({100 * km_independent / km_infra:.2f} %)")
    print(f"separated infrastructure: {km_infra:.2f} km")
    return km_missing, km_independent, km_infra


def plot_edges_to_strokes(brussels_region, infra, edges_full, candidate_edges_n,
                          candidate_strokes, top30_strokes):
    """F1: zoom on a cluster of strokes, (a) ranked edges, (b) strokes and top 30."""
    xmin, ymin, xmax, ymax = top30_strokes.loc[ZOOM_STROKES].total_bounds
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = max(xmax - xmin, ymax - ymin) / 2 + 450
    window = box(cx - half, cy - half, cx + half, cy + half)

    edges_sorted = edges_full.sort_values("strava_trips", ascending=False).reset_index(drop=True)
    candidates = edges_sorted.head(candidate_edges_n)
    in_win = lambda gdf: gdf[gdf.intersects(window)]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 4.3), constrained_layout=True)
    norm = LogNorm(vmin=max(candidates["strava_trips"].min(), 1), vmax=candidates["strava_trips"].max())

    for ax in (ax_a, ax_b):
        in_win(edges_full).plot(ax=ax, color=LIGHT_GREY, linewidth=0.5, zorder=0)
        in_win(infra).plot(ax=ax, color=INFRA_GREY, linewidth=1.6, zorder=1)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        strip_axes(ax)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=0.6, ec="black"))

    # (a) ranked edges coloured by yearly volume
    cand_win = in_win(candidates).sort_values("strava_trips")
    cand_win.plot(ax=ax_a, column="strava_trips", cmap="viridis_r", norm=norm, linewidth=1.6, zorder=2)
    sm = plt.cm.ScalarMappable(norm=norm, cmap="viridis_r")
    cb = fig.colorbar(sm, ax=ax_a, location="bottom", fraction=0.05, pad=0.02, aspect=30)
    ticks = [t for t in (5_000, 10_000, 20_000, 40_000) if norm.vmin <= t <= norm.vmax]
    cb.set_ticks(ticks, labels=[f"{t:,}".replace(",", ".") for t in ticks])
    cb.minorticks_off()
    cb.set_label("Strava-ritten per straatsegment (2024)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax_a.set_title("a. Drukste straatsegmenten\nzonder afgescheiden fietspad", loc="left")

    # locator inset
    ax_in = ax_a.inset_axes([0.0, 0.70, 0.30, 0.30])
    brussels_region.plot(ax=ax_in, color="white", edgecolor="black", linewidth=0.4)
    gpd.GeoSeries([window], crs=edges_full.crs).boundary.plot(ax=ax_in, color=VUB_ORANGE, linewidth=1.0)
    strip_axes(ax_in)
    for spine in ax_in.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color("#7A7A7A")

    # (b) strokes >= 250 m, top 30 highlighted
    long_strokes = in_win(candidate_strokes[candidate_strokes["length"] > 250])
    other = long_strokes[~long_strokes.index.isin(top30_strokes.index)]
    other.plot(ax=ax_b, color="#7A7A7A", linewidth=1.2, zorder=2)
    top_win = in_win(top30_strokes)
    top_win.plot(ax=ax_b, color=VUB_BLUE, linewidth=2.6, zorder=3)
    annotate_strokes(ax_b, top_win, fontsize=7, offset_fn=lambda idx: ZOOM_LABEL_OFFSETS.get(idx, (8, 8)))
    ax_b.add_artist(ScaleBar(1, location="upper right", length_fraction=0.25, box_alpha=0.7,
                             font_properties={"size": 6}))
    ax_b.set_title("b. Samengevoegd tot assen (≥ 250 m):\nde 30 drukste", loc="left")
    ax_b.legend(
        handles=[
            Line2D([], [], color=VUB_BLUE, lw=2.6, label="Top 30 drukste assen"),
            Line2D([], [], color="#7A7A7A", lw=1.2, label="Andere assen ≥ 250 m"),
            Line2D([], [], color=INFRA_GREY, lw=1.6, label="Bestaand afgescheiden fietspad"),
        ],
        loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5,
    )

    fig.savefig(f"{OUT_DIR}/fig_p1_edges_to_strokes.png", facecolor="white")
    plt.close(fig)


def plot_stroke_types(brussels_region, infra, top30_strokes, km_missing, km_independent):
    """F2: the 30 strokes split into missing links and independent high-traffic links."""
    is_missing = top30_strokes.index.isin(MISSING_LINKS)
    fig, ax = plt.subplots(figsize=(6.0, 5.6), constrained_layout=True)
    brussels_region.boundary.plot(ax=ax, color="black", linewidth=0.6, alpha=0.7)
    infra.plot(ax=ax, color=INFRA_GREY, linewidth=0.6, zorder=0)
    top30_strokes[~is_missing].plot(ax=ax, color=VUB_BLUE, linewidth=2.4, zorder=2)
    top30_strokes[is_missing].plot(ax=ax, color=VUB_ORANGE, linewidth=2.4, zorder=3)
    annotate_strokes(ax, top30_strokes, fontsize=6.5)
    strip_axes(ax)
    ax.add_artist(ScaleBar(1, location="lower right", length_fraction=0.2, font_properties={"size": 7}))
    ax.legend(
        handles=[
            Line2D([], [], color=VUB_ORANGE, lw=2.4,
                   label=f"Ontbrekende schakels ({is_missing.sum()} assen, {km_missing:.1f} km)".replace(".", ",")),
            Line2D([], [], color=VUB_BLUE, lw=2.4,
                   label=f"Zelfstandige drukke assen ({(~is_missing).sum()} assen, {km_independent:.1f} km)".replace(".", ",")),
            Line2D([], [], color=INFRA_GREY, lw=1.2, label="Bestaande afgescheiden fietsinfrastructuur"),
        ],
        loc="upper left", frameon=False, fontsize=7.5,
    )
    fig.savefig(f"{OUT_DIR}/fig_p2_stroke_types.png", facecolor="white")
    plt.close(fig)


def plot_infra_definition(brussels_region, infra_separated):
    """F4: the separated-infrastructure definition used, next to a broader one."""
    network = loading_brussels_cycling_network().clip(brussels_region)
    other = network[network["type_nl"].isin(NOT_SEPARATED_TYPES)]
    km = other.assign(km=other.length / 1000).groupby("type_nl")["km"].sum()
    print("not counted as separated (km, line length in BHG):", km.round(1).to_dict())

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), constrained_layout=True)
    titles = ["a. Gebruikt: enkel afgescheiden", "b. Mogelijk: alle fietspaden"]
    for ax, title, with_other in zip(axes, titles, (False, True)):
        brussels_region.boundary.plot(ax=ax, color="#7A7A7A", linewidth=0.6)
        infra_separated.plot(ax=ax, color=DEF_GREY, linewidth=0.9, zorder=2)
        if with_other:
            other.plot(ax=ax, color=DEF_GREEN, linewidth=0.9, zorder=3)
        strip_axes(ax)
        ax.set_title(title, loc="left", fontsize=10)
    fig.legend(
        handles=[Line2D([], [], color=DEF_GREY, lw=2, label="Afgescheiden fietsinfrastructuur"),
                 Line2D([], [], color=DEF_GREEN, lw=2, label="Geschilderd fietspad, fietsbusstrook, fietsstraat")],
        loc="outside lower center", ncol=1, frameon=False, fontsize=9,
    )
    fig.savefig(f"{OUT_DIR}/fig_p4_infra_definition.png", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def nl_thousands(x, _=None):
    return f"{x:,.0f}".replace(",", ".")


def plot_stroke_volumes(stroke_daily, counters_daily):
    """F3: average predicted cyclists per weekday on the 30 strokes, ranked, vs the counters."""
    per_stroke = stroke_daily.groupby("stroke_index")["predicted"].mean().sort_values(ascending=False)
    per_counter = counters_daily.groupby("identifier_counter")["counter_trips"].mean()
    counter_max, counter_median = per_counter.max(), per_counter.median()
    is_missing = per_stroke.index.isin(MISSING_LINKS)
    colours = np.where(is_missing, VUB_ORANGE, VUB_BLUE)

    fig, ax = plt.subplots(figsize=(12.3, 3.85), constrained_layout=True)
    x = np.arange(len(per_stroke))
    ax.bar(x, per_stroke.values, width=0.64, color=colours, zorder=2)

    ref_style = dict(color="#4D4D4D", linewidth=1.1, linestyle=(0, (4, 3)), zorder=3)
    ax.axhline(counter_max, **ref_style)
    ax.axhline(counter_median, **ref_style)
    ax.text(len(x) - 0.4, counter_max + 120, f"Drukste teller ({nl_thousands(round(counter_max, -1))})",
            ha="right", va="bottom", fontsize=11, color="#4D4D4D")
    ax.text(len(x) - 0.4, counter_median + 120,
            f"Mediaan van de {len(per_counter)} tellers ({nl_thousands(round(counter_median, -1))})",
            ha="right", va="bottom", fontsize=11, color="#4D4D4D")
    ax.text(0, per_stroke.iloc[0] + 120, nl_thousands(round(per_stroke.iloc[0], -2)),
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#262626")

    ax.set_xticks(x, [str(i) for i in per_stroke.index], fontsize=11)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_xlabel("As (nummer op de kaart)", fontsize=11, color="#4D4D4D")
    ax.set_ylim(0, per_stroke.max() * 1.12)
    ax.yaxis.set_major_formatter(nl_thousands)
    ax.tick_params(axis="y", labelsize=11, length=0, colors="#4D4D4D")
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_ylabel("Fietsers per werkdag", fontsize=11, color="#4D4D4D")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#BFBFBF")
    ax.legend(
        handles=[Rectangle((0, 0), 1, 1, color=VUB_ORANGE, label="Ontbrekende schakel"),
                 Rectangle((0, 0), 1, 1, color=VUB_BLUE, label="Zelfstandige drukke as")],
        loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11,
        handlelength=1.2, handleheight=1.0,
    )
    fig.savefig(f"{OUT_DIR}/fig_p3_stroke_volumes.png", facecolor="white")
    plt.close(fig)

    n_above = int((per_stroke > counter_median).sum())
    print(f"busiest stroke {per_stroke.index[0]}: {per_stroke.iloc[0]:.0f}/weekday; "
          f"busiest counter {per_counter.idxmax()}: {counter_max:.0f}; median counter {counter_median:.0f}; "
          f"{n_above}/30 strokes above the counter median")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    brussels_region, infra, edges_full = load_inputs()

    top30_strokes, top30_edges, candidate_strokes = top30_strokes_iterative(
        edges_full=edges_full, n_start=500, n_step=100, length_min=250, max_iter=50,
        return_candidates=True,
    )
    km_missing, km_independent, _ = check_against_paper(top30_strokes, infra)

    # number of most-trafficked edges used in the final COINS iteration (coloured in panel a)
    candidate_edges_n = candidate_strokes.attrs["n_edges"]

    plot_edges_to_strokes(brussels_region, infra, edges_full, candidate_edges_n, candidate_strokes, top30_strokes)
    plot_stroke_types(brussels_region, infra, top30_strokes, km_missing, km_independent)
    plot_stroke_volumes(predict_stroke_daily_volumes(top30_edges), counter_daily_volumes())
    plot_infra_definition(brussels_region, infra)
    print(f"Figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
