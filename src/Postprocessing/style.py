"""
Shared figure style.
"""

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BLUE_ORANGE = [
    "#002BFF",
    "#1A66FF",
    "#3399FF",
    "#66CCFF",
    "#FFCC66",
    "#FF9933",
    "#FF661A",
    "#FF2B00",
]

COLORMAP = LinearSegmentedColormap.from_list("BluetoOrange", BLUE_ORANGE, N=256)

WIDTH_CM = 15
HEIGHT_CM = 11
# Size of one cell of a figure (a panel with its labels, colorbar and its share
# of a legend). Every figure made with `create_subplots` / `create_figure` is a
# whole number of cells (e.g. 2 x 1 cells = 27 x 12.5 cm for two panels side
# by side) and is saved at exactly that size, so all figures share one scale.
CELL_WIDTH_CM = 13.5
CELL_HEIGHT_CM = 12.5
FONT_SIZE = 14
CM_TO_IN = 1 / 2.54


def colors(n):
    """Pick evenly spaced colors from the project colormap.

    Args:
        n (int): Number of colors.

    Returns:
        numpy.ndarray: RGBA colors, shape `(n, 4)`.
    """
    return COLORMAP(np.linspace(0, 1, n))


def setup_style():
    """Apply the project style to every figure created afterwards."""
    mpl.rcParams.update(
        {
            "lines.linewidth": 1.5,
            "axes.linewidth": 1.5,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "figure.figsize": (CELL_WIDTH_CM * CM_TO_IN, CELL_HEIGHT_CM * CM_TO_IN),
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "legend.frameon": True,
            "legend.edgecolor": "black",
            "legend.fancybox": False,
        }
    )
