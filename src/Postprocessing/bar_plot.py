"""
Bar plot: grouped bars over categories.
"""

import numpy as np

from .helpers import create_subplots, label_axes, save_figure
from .style import colors, setup_style


def bar_plot(
    categories,
    heights,
    labels=None,
    bar_colors=None,
    edgecolors=None,
    hatches=None,
    errors=None,
    group_width=0.76,
    xlabel=None,
    ylabel=None,
    title=None,
    ax=None,
    path=None,
):
    """Draw one group of bars per category, one bar per series in each group.

    The categories sit at x = 0, 1, 2, ... and are used as tick labels, so
    other plot types can be drawn on the same positions (e.g. `xy_plot` on a
    `twin_axis`).

    Args:
        categories (list): Category of each group, used as tick label.
        heights (list[array-like]): One array of bar heights per series,
            with one value per category.
        labels (list[str]): Legend label per series (the legend itself is
            left to the caller, e.g. `shared_legend` or `figure_legend`).
        bar_colors (list): Fill colour per series; defaults to evenly spaced
            colours from the project colormap.
        edgecolors (list): Edge (and error bar) colour per series; defaults
            to the fill colour.
        hatches (list[str]): Hatch per series (None for plain), e.g. "//".
        errors (list): Error bars per series (None for none): an array of
            symmetric errors or a `(2, n)` array of lower and upper errors.
        group_width (float): Width of each group of bars, in category units.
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

    n_series = len(heights)
    if labels is None:
        labels = [None] * n_series
    if bar_colors is None:
        bar_colors = colors(n_series)
    if edgecolors is None:
        edgecolors = bar_colors
    if hatches is None:
        hatches = [None] * n_series
    if errors is None:
        errors = [None] * n_series

    x = np.arange(len(categories))
    width = group_width / n_series
    for k, (height, label, color, edge, hatch, error) in enumerate(
        zip(heights, labels, bar_colors, edgecolors, hatches, errors)
    ):
        offset = (k - (n_series - 1) / 2) * width
        ax.bar(
            x + offset,
            height,
            width,
            yerr=error,
            color=color,
            edgecolor=edge,
            hatch=hatch,
            linewidth=0.8,
            capsize=2.5,
            error_kw={"ecolor": edge, "elinewidth": 0.8},
            label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" if isinstance(c, (int, float)) else str(c) for c in categories])
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, alpha=0.6)
    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
