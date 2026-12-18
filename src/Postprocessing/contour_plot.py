"""
Filled contour plot, optionally with labelled contour lines.
"""

import numpy as np

from .helpers import create_subplots, label_axes, save_figure
from .style import COLORMAP, setup_style


def contour_plot(
    x,
    y,
    z,
    levels=20,
    line_levels=None,
    line_label_format="{:g}",
    xlabel=None,
    ylabel=None,
    title=None,
    colorbar_label=None,
    ax=None,
    path=None,
):
    """Plot a 2-D field as filled contours.

    Args:
        x (array-like): Coordinates along the horizontal axis.
        y (array-like): Coordinates along the vertical axis.
        z (array-like): Values to colour, shape `(len(y), len(x))`.
        levels (int or array-like): Number of filled bands, or explicit band
            boundaries.
        line_levels (array-like): Values at which black contour lines are
            drawn on top of the filled bands and labelled; none if omitted.
        line_label_format (str): Format of the line labels, e.g. "{:g} h".
        xlabel (str): Horizontal axis label.
        ylabel (str): Vertical axis label.
        title (str): Axis title.
        colorbar_label (str): Colorbar label.
        ax (matplotlib.axes.Axes): Axis to draw into, e.g. one panel of a
            multi-panel figure. A new figure is created if omitted.
        path (str or pathlib.Path): If given, the figure is saved there.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure and
        its axis, so callers can add reference lines before saving.
    """
    setup_style()
    if ax is None:
        fig, ax = create_subplots()
    else:
        fig = ax.figure

    filled = ax.contourf(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(z, dtype=float),
        levels=levels,
        cmap=COLORMAP,
    )
    fig.colorbar(filled, ax=ax, pad=0.02, label=colorbar_label)
    if line_levels is not None:
        lines = ax.contour(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(z, dtype=float),
            levels=line_levels,
            colors="black",
            linewidths=0.8,
        )
        ax.clabel(lines, fmt=lambda value: line_label_format.format(value), fontsize="x-small")

    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
