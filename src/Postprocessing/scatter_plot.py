"""
Scatter plot: markers without connecting lines.
"""

import numpy as np

from .helpers import create_subplots, label_axes, save_figure
from .style import setup_style


def scatter_plot(
    x,
    y,
    marker="o",
    markersize=8,
    facecolor="white",
    edgecolor="black",
    label=None,
    xlabel=None,
    ylabel=None,
    title=None,
    ax=None,
    path=None,
):
    """Plot points as markers, e.g. a design point on top of a map.

    Args:
        x, y (float or array-like): Point coordinates.
        marker (str): Marker shape, e.g. "o" or "*".
        markersize (float): Marker size [pt].
        facecolor: Fill colour of the markers.
        edgecolor: Edge colour of the markers.
        label (str): Legend label (the legend itself is left to the caller,
            e.g. `shared_legend`).
        xlabel (str): Horizontal axis label.
        ylabel (str): Vertical axis label.
        title (str): Axis title.
        ax (matplotlib.axes.Axes): Axis to draw into. A new figure is created
            if omitted.
        path (str or pathlib.Path): If given, the figure is saved there.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure and
        its axis.
    """
    setup_style()
    if ax is None:
        fig, ax = create_subplots()
    else:
        fig = ax.figure

    ax.plot(
        np.atleast_1d(x),
        np.atleast_1d(y),
        marker=marker,
        markersize=markersize,
        markerfacecolor=facecolor,
        markeredgecolor=edgecolor,
        linestyle="none",
        label=label,
    )
    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
