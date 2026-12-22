import argparse
import os

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv

from src.plotting_utilities import setup_plotting
plt.style.use('thesis_b5')
full_width_inch, full_height_inch = plt.rcParams['figure.figsize']

DEFAULT_SIGMAS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20]


def parse_args() -> argparse.Namespace:
    load_dotenv()
    results_path = os.getenv("RESULTS_PATH", "results")

    parser = argparse.ArgumentParser(
        description="Create Figure 8 (edge-infrastructure matching mosaic) from the final CSV only."
    )
    parser.add_argument(
        "--input_csv",
        default=f"{results_path}/datasets/infrastructure_grid_final_run.csv",
        help="Path to infrastructure_grid_final_run.csv",
    )
    parser.add_argument(
        "--output_figure",
        default=f"{results_path}/figures/appendix/figure_8_edge_infra_matching.pdf",
        help="Path to save the output figure",
    )
    parser.add_argument(
        "--measure_to_consider",
        default="f1_score",
        help="Metric prefix used for threshold column (default: f1_score)",
    )
    parser.add_argument(
        "--sigma_values",
        type=int,
        nargs="+",
        default=DEFAULT_SIGMAS,
        help="Sigma values to display in the lower panels",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=500,
        help="Output figure DPI",
    )
    return parser.parse_args()


def load_grid_from_csv(csv_path: str) -> gpd.GeoDataFrame:
    df = pd.read_csv(csv_path)
    if "geometry" not in df.columns:
        raise ValueError(f"Missing geometry column in CSV: {csv_path}")

    df["geometry"] = gpd.GeoSeries.from_wkt(df["geometry"])
    grid = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:31370")

    if "infrastructure" not in grid.columns:
        raise ValueError(f"Missing infrastructure column in CSV: {csv_path}")

    grid["infrastructure"] = (
        grid["infrastructure"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    )

    for column in grid.columns:
        if column not in ["infrastructure", "geometry"]:
            grid[column] = pd.to_numeric(grid[column], errors="coerce")

    return grid


def get_threshold_column(grid: gpd.GeoDataFrame, measure_to_consider: str) -> str:
    legacy_col = f"{measure_to_consider}_treshold"
    corrected_col = f"{measure_to_consider}_threshold"

    if legacy_col in grid.columns:
        return legacy_col
    if corrected_col in grid.columns:
        return corrected_col

    raise ValueError(
        f"Could not find threshold column for measure '{measure_to_consider}'. "
        f"Expected one of: {legacy_col}, {corrected_col}."
    )


def create_figure(grid: gpd.GeoDataFrame, measure_to_consider: str, sigma_values: list[int], dpi: int):
    threshold_col = get_threshold_column(grid, measure_to_consider)

    fig, axes = plt.subplot_mosaic(
        #[
        #    [".", ".", "1", "1", "1", "1", ".", "."],
        #    ["s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11"],
        #    ["s12", "s13", "s14", "s15", "s17", "s18", "s19", "s20"],
        #],
        [
            [ "1", "1", "1", "1"],
            [ ".", ".", ".", "."],
            ["s4", "s5", "s6", "s7"],
            [ "s8", "s9", "s10", "s11"],
            ["s12", "s13", "s14", "s15"],
            ["s17", "s18", "s19", "s20"],
        ],
        figsize=(full_width_inch, full_height_inch/1.3),
        dpi=dpi,
        gridspec_kw={"height_ratios": [2,0.1 ,1, 1,1,1],"hspace": 0.15, "wspace": 0.05},
    )

    grid.plot(ax=axes["1"], column=threshold_col, cmap="viridis", alpha=0.5)
    grid[grid["infrastructure"] == True].plot(
        ax=axes["1"],
        facecolor="none",
        edgecolor="black",
        linewidth=0.25,
        label="Grid cells with Infrastructure",
    )
    grid[grid["infrastructure"] == False].plot(
        ax=axes["1"],
        facecolor="white",
        edgecolor="black",
        linewidth=0.25,
        label="Grid cells",
    )
    axes["1"].set_xticks([])
    axes["1"].set_yticks([])

    grid["iterative_column"] = pd.to_numeric(grid[threshold_col], errors="coerce").astype(float)

    for sigma in sigma_values:
        axis_key = f"s{sigma}"
        if axis_key not in axes:
            continue

        f1_col = f"f1_score_SIGMA{sigma}"
        rec_col = f"recall_pct_SIGMA{sigma}"
        prec_col = f"precision_pct_SIGMA{sigma}"

        if not all(col in grid.columns for col in [f1_col, rec_col, prec_col]):
            axes[axis_key].axis("off")
            continue

        temp = grid[["infrastructure", rec_col, f1_col, prec_col, "geometry"]].copy()
        temp.dropna(subset=[rec_col, f1_col, prec_col], inplace=True)
        if not temp.empty:
            temp.plot(ax=axes[axis_key], color="red")

        grid.plot(ax=axes[axis_key], column="iterative_column", cmap="viridis", alpha=0.5)
        axes[axis_key].set_xticks([])
        axes[axis_key].set_yticks([])
        grid.loc[temp.index, "iterative_column"] = temp[f1_col]

        grid[grid["infrastructure"] == True].plot(
            ax=axes[axis_key],
            facecolor="none",
            edgecolor="black",
            linewidth=0.10,
            label="Grid cells with Infrastructure",
        )
        grid[grid["infrastructure"] == False].plot(
            ax=axes[axis_key],
            facecolor="white",
            edgecolor="black",
            linewidth=0.10,
            label="Grid cells",
        )
        axes[axis_key].text(
            0.01,
            0.98,
            fr"$\sigma = {sigma}$",
            transform=axes[axis_key].transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
        )
    fig.subplots_adjust(top=0.99, bottom=0.01, left=0.01, right=0.99, hspace=0.00, wspace=0.05)
    fig.text(
        0.28,
        0.99,
        r"$\mathbf{(a.)}$",
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
    )

    fig.text(
        0.0,
        0.70,
        r"$\mathbf{(b.)}$",
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
    )

    return fig


def main() -> None:
    args = parse_args()
    setup_plotting()

    grid = load_grid_from_csv(args.input_csv)
    fig = create_figure(
        grid=grid,
        measure_to_consider=args.measure_to_consider,
        sigma_values=args.sigma_values,
        dpi=args.dpi,
    )

    os.makedirs(os.path.dirname(args.output_figure), exist_ok=True)
    fig.savefig(args.output_figure, dpi=args.dpi)


if __name__ == "__main__":
    main()