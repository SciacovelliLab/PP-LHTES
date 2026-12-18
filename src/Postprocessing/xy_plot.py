"""
XY line plot.
"""

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .helpers import create_subplots, label_axes, save_figure
from .style import colors, setup_style


def xy_plot(
    x,
    y,
    labels=None,
    line_colors=None,
    linestyles=None,
    markers=None,
    yerr=None,
    legend_below=False,
    legend_ncols=1,
    legend_title=None,
    legend_offset=0.15,
    legend_kwargs=None,
    xlabel=None,
    ylabel=None,
    title=None,
    xscale=None,
    yscale=None,
    xticks=None,
    xlim=None,
    ylim=None,
    grid=True,
    ax=None,
    path=None,
):
    """Plot one or more line series against a shared axis.

    Args:
        x (list[array-like]): One array of x values per series.
        y (list[array-like]): One array of y values per series.
        labels (list[str]): Legend label per series; no legend if omitted.
        line_colors (list): Colour per series; defaults to evenly spaced
            colours from the project colormap.
        linestyles (list[str]): Line style per series; defaults to solid.
        markers (list[str]): Marker per series (None for none); defaults to
            no markers.
        yerr (list): Error bars per series (None for none): an array of
            symmetric errors or a `(2, n)` array of lower and upper errors.
        legend_below (bool): Place the legend under the axes instead of
            inside them, so it cannot cover the data.
        legend_ncols (int): Number of legend columns.
        legend_title (str): Legend title.
        legend_offset (float): With `legend_below`, distance from the bottom
            of the axes to the top of the legend, in axes fractions.
        legend_kwargs (dict): Further options of the legend (e.g. `loc`,
            `fontsize`).
        xlabel (str): Horizontal axis label.
        ylabel (str): Vertical axis label.
        title (str): Axis title.
        xscale, yscale (str): Axis scales, e.g. "log"; linear if omitted.
        xticks (array-like): Put the horizontal ticks exactly at these values,
            labelled plainly (e.g. the tested values of a parameter on a log
            axis).
        xlim, ylim (tuple[float, float]): Axis limits.
        grid (bool): Draw the dotted grid (off for a twin axis, whose grid
            would duplicate the main one).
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

    if labels is None:
        labels = [None] * len(x)
    if line_colors is None:
        line_colors = colors(len(x))
    if linestyles is None:
        linestyles = ["-"] * len(x)
    if markers is None:
        markers = [None] * len(x)
    if yerr is None:
        yerr = [None] * len(x)

    for x_i, y_i, label, color, linestyle, marker, err in zip(
        x, y, labels, line_colors, linestyles, markers, yerr
    ):
        if err is None:
            ax.plot(x_i, y_i, label=label, color=color, linestyle=linestyle, marker=marker)
        else:
            ax.errorbar(
                x_i, y_i, yerr=err, label=label, color=color, linestyle=linestyle,
                marker=marker, markeredgecolor="white", markeredgewidth=0.5,
                capsize=2.5, elinewidth=0.8,
            )

    if grid:
        ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.6)
    if xscale is not None:
        ax.set_xscale(xscale)
    if yscale is not None:
        ax.set_yscale(yscale)
    if xticks is not None:
        ax.xaxis.set_major_locator(FixedLocator(list(xticks)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
        ax.xaxis.set_minor_locator(NullLocator())
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    if any(label is not None for label in labels):
        options = {"ncols": legend_ncols, "title": legend_title}
        if legend_below:
            options.update(
                loc="upper center",
                bbox_to_anchor=(0.5, -legend_offset),
                handlelength=1.5,
                columnspacing=1.0,
            )
        options.update(legend_kwargs or {})
        ax.legend(**options)

    label_axes(ax, xlabel, ylabel, title)

    if path is not None:
        save_figure(fig, path)

    return fig, ax
