"""Shared styling for figures."""

from matplotlib import pyplot as plt
from matplotlib import ticker
import numpy as np

CM_PER_INCH = 2.54


def cm_to_inches(length_cm: float) -> float:
    """Converts centimetres to inches."""
    return length_cm / CM_PER_INCH


def setup_plotting(
    fontsize_labels: float = 8,
    fontsize_ticks: float = 6,
    fontsize_title: float = 12,
    fontsize_legend: float = 8,
) -> tuple[dict, dict, dict, dict]:
    """Switches to the LaTeX fonts of the paper.

    Args:
        fontsize_labels: Size of axis labels.
        fontsize_ticks: Size of tick labels.
        fontsize_title: Size of titles.
        fontsize_legend: Size of legends.

    Returns:
        Font settings for labels, ticks, titles and legends.
    """
    plt.rcParams.update({"font.family": "serif", "text.usetex": True})
    sizes = (fontsize_labels, fontsize_ticks, fontsize_title, fontsize_legend)
    return tuple({"fontsize": size, "fontfamily": "serif"} for size in sizes)


def set_spines_width(ax: plt.Axes, width: float = 0.5) -> None:
    """Sets the line width of the frame around a plot."""
    for spine in ax.spines.values():
        spine.set_linewidth(width)


def strip_axes(ax: plt.Axes) -> None:
    """Removes the ticks and the frame, for maps."""
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


class ZeroIncludingMaxNLocator(ticker.MaxNLocator):
    """Places round ticks and always includes zero."""

    def tick_values(self, vmin: float, vmax: float) -> np.ndarray:
        """Returns the tick positions between two values."""
        return np.union1d(super().tick_values(vmin, vmax), [0])
