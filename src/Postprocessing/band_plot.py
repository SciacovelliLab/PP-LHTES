"""
Band plot: shaded areas between a lower and an upper curve.
"""

from .helpers import create_subplots, label_axes, save_figure
from .style import colors, setup_style


def band_plot(
    x,
    lower,
    upper,
    labels=None,
    band_colors=None,
    alpha=0.25,
    xlabel=None,
    ylabel=None,
    title=None,
    ax=None,
    path=None,
):
    """Shade the area between `lower` and `upper` for one or more series,
    e.g. the spread of measurements or a confidence interval.

    Args:
        x (list[array-like]): One array of x values per band.
        lower (list[array-like]): Lower edge per band.
        upper (list[array-like]): Upper edge per band.
        labels (list[str]): Legend label per band; no legend if omitted.
        band_colors (list): Colour per band; defaults to evenly spaced
            colours from the project colormap.
        alpha (float): Opacity of the bands.
        xlabel (str): Horizontal axis label.
        ylabel (str): Vertical axis label.
        title (str): Axis title.
        ax (matplotlib.axes.Axes): Axis to draw into, e.g. together with
            `xy_plot` curves. A new figure is created if omitted.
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

    if labels is None:
        labels = [None] * len(x)
    if band_colors is None:
        band_colors = colors(len(x))

    for x_i, low, high, label, color in zip(x, lower, upper, labels, band_colors):
        ax.fill_between(x_i, low, high, color=color, alpha=alpha, linewidth=0, label=label)

    if any(label is not None for label in labels):
        ax.legend()
    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
