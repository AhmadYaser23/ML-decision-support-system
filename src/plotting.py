"""One chart style for every figure in the report.

Colours follow a colourblind-safe categorical order: blue for the first
series (and single-series charts), orange for the second. Late orders are
always orange and on-time orders always blue, in every figure.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import FIGURES_DIR

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"       # titles, values
INK_2 = "#666666"     # axis labels, ticks, notes, reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "On time", 1: "Late"}

# White box behind value labels, so a reference line never runs through the text.
LABEL_BOX = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none")

# Diverging map for correlations: blue (negative), grey (zero), red (positive).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c93536"]
)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    })


def reference_line(ax, value: float, label: str, horizontal: bool = True) -> None:
    """Dashed line for a reference value (e.g. the overall late rate), with its label."""
    style = dict(color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2.5)
    if horizontal:
        ax.axhline(value, **style)
        ax.annotate(label, xy=(1, value), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK_2, fontsize=9)
    else:
        ax.axvline(value, **style)
        ax.annotate(label, xy=(value, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    color=INK_2, fontsize=9)


def save(fig, name: str) -> None:
    """Save a figure for the report as reports/figures/<name>.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
