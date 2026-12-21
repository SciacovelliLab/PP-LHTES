"""
Heatmap plot.
"""

import numpy as np

from .helpers import create_subplots, label_axes, save_figure
from .style import COLORMAP, setup_style


def _centers_to_edges(centers):
    """Convert 1-D cell-centre coordinates to cell-edge coordinates."""
    centers = np.asarray(centers, dtype=float)
    mid = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate([[2 * centers[0] - mid[0]], mid, [2 * centers[-1] - mid[-1]]])


def _tick_labels(values, max_decimals=6):
    """Format values with the fewest decimals that represent all of them."""
    values = np.asarray(values, dtype=float)
    for decimals in range(max_decimals + 1):
        if np.allclose(np.round(values, decimals), values):
            break
    return [f"{v:.{decimals}f}" for v in values]


def heatmap_plot(
    x,
    y,
    z,
    xlabel=None,
    ylabel=None,
    title=None,
    colorbar_label=None,
    categorical=False,
    missing_color="lightgrey",
    vmin=None,
    vmax=None,
    colorbar=True,
    xticks=None,
    yticks=None,
    ax=None,
    path=None,
):
    """Plot a 2-D field as a heatmap.

    Args:
        x (array-like): Cell-centre coordinates along the horizontal axis.
        y (array-like): Cell-centre coordinates along the vertical axis.
        z (array-like): Values to colour, shape `(len(y), len(x))`.
        xlabel (str): Horizontal axis label.
        ylabel (str): Vertical axis label.
        title (str): Axis title.
        colorbar_label (str): Colorbar label.
        categorical (bool): If True, every cell gets the same size and the
            ticks are labelled with the `x`/`y` values (useful for parameter
            sweeps on non-uniform grids). If False, cells are placed at their
            physical coordinates.
        missing_color: Colour of cells whose value is `nan` (e.g. cases
            without a result).
        vmin, vmax (float): Limits of the colour scale; data range if
            omitted. Set them to share one scale between panels.
        colorbar (bool): Draw a colorbar next to the axis. Turn it off to
            draw one shared colorbar for several panels, e.g.
            `fig.colorbar(ax.collections[0], ax=axes)`.
        xticks, yticks (array-like): Without `categorical`, put the ticks
            exactly at these values, labelled plainly (e.g. at every grid
            value of a non-uniform grid).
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

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if categorical:
        x_edges = np.arange(len(x) + 1) - 0.5
        y_edges = np.arange(len(y) + 1) - 0.5
    else:
        x_edges = _centers_to_edges(x)
        y_edges = _centers_to_edges(y)

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        np.asarray(z, dtype=float),
        cmap=COLORMAP.with_extremes(bad=missing_color),
        shading="flat",
        vmin=vmin,
        vmax=vmax,
    )
    if colorbar:
        fig.colorbar(mesh, ax=ax, pad=0.02, label=colorbar_label)

    if categorical:
        ax.set_xticks(np.arange(len(x)), _tick_labels(x))
        ax.set_yticks(np.arange(len(y)), _tick_labels(y))
        ax.tick_params(which="minor", bottom=False, top=False, left=False, right=False)
    else:
        if xticks is not None:
            ax.set_xticks(xticks, _tick_labels(xticks))
        if yticks is not None:
            ax.set_yticks(yticks, _tick_labels(yticks))

    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
