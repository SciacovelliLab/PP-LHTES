"""
Box plot: distribution of samples per category, optionally with the samples.
"""

import numpy as np

from .helpers import create_subplots, label_axes, save_figure
from .style import colors, setup_style


def box_plot(
    categories,
    values,
    color=None,
    whiskers=(0, 100),
    show_points=True,
    jitter=0.12,
    width=0.5,
    xlabel=None,
    ylabel=None,
    title=None,
    ax=None,
    path=None,
):
    """Draw one box per category: median, interquartile range and whiskers.

    The categories sit at x = 0, 1, 2, ... and are used as tick labels, so
    other plot types can be drawn on the same positions (e.g. `scatter_plot`
    to mark one sample per category).

    Args:
        categories (list): Category of each box, used as tick label.
        values (list[array-like]): Samples of each category.
        color: Colour of the boxes and points; defaults to the first colour
            of the project colormap.
        whiskers (tuple[float, float]): Percentiles the whiskers reach;
            (0, 100) for the full range (no outliers drawn).
        show_points (bool): Draw the individual samples, spread horizontally
            by `jitter` so they do not overlap.
        jitter (float): Half-width of the horizontal spread of the points,
            in category units (the spread is reproducible).
        width (float): Box width, in category units.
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
    if color is None:
        color = colors(1)[0]

    x = np.arange(len(categories))
    boxes = ax.boxplot(
        [np.asarray(v, dtype=float) for v in values],
        positions=x,
        widths=width,
        whis=whiskers,
        patch_artist=True,
        showfliers=False,
        zorder=3,
    )
    for box in boxes["boxes"]:
        box.set(facecolor=color, alpha=0.35, edgecolor=color)
    for part in ("whiskers", "caps", "medians"):
        for line in boxes[part]:
            line.set(color=color)
    for line in boxes["medians"]:
        line.set_linewidth(1.5)

    if show_points:
        rng = np.random.default_rng(0)
        for x_i, v in zip(x, values):
            spread = rng.uniform(-jitter, jitter, size=len(v))
            ax.plot(
                x_i + spread, v, linestyle="none", marker="o", markersize=2.5,
                color=color, alpha=0.5, markeredgewidth=0, zorder=4,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" if isinstance(c, (int, float)) else str(c) for c in categories])
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, alpha=0.6)
    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
