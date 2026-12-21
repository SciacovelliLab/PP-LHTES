"""
Figure layout and decoration helpers shared by the plot types: figure and
panel grids, panel labels, figure legends, shared colorbars, twin axes,
zoom windows; saving figures to file.
"""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from .style import CELL_HEIGHT_CM, CELL_WIDTH_CM, CM_TO_IN, setup_style


def label_axes(ax, xlabel=None, ylabel=None, title=None):
    """Apply the labels that every plot type shares.

    Args:
        ax (matplotlib.axes.Axes): Axis to label.
        xlabel (str): Horizontal axis label.
        ylabel (str): Vertical axis label.
        title (str): Axis title.
    """
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)


def figure_size(width=1.0, height=1.0):
    """Figure size in inches, in cells (`CELL_WIDTH_CM` x `CELL_HEIGHT_CM`).

    Args:
        width (float): Width in cells (e.g. 2 for two panels side by side).
        height (float): Height in cells.

    Returns:
        tuple[float, float]: `(width, height)` in inches, for `figsize=`.
    """
    return (width * CELL_WIDTH_CM * CM_TO_IN, height * CELL_HEIGHT_CM * CM_TO_IN)


def _set_spacing(fig, wspace, hspace):
    spacing = {"wspace": wspace}
    if hspace is not None:
        spacing["hspace"] = hspace
    fig.get_layout_engine().set(**spacing)


def create_figure(width=1.0, height=1.0, wspace=0.12, hspace=None):
    """Empty figure of `width` x `height` cells, for custom layouts.

    Use it instead of `create_subplots` when the panels do not form a plain
    grid (e.g. with `fig.add_gridspec`). Like `create_subplots`, the figure
    uses the constrained layout and is saved at exactly its size by
    `save_figure`.

    Args:
        width (float): Width in cells.
        height (float): Height in cells.
        wspace, hspace: See `create_subplots`.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    setup_style()
    fig = plt.figure(figsize=figure_size(width, height), layout="constrained")
    _set_spacing(fig, wspace, hspace)
    fig._fixed_size = True
    return fig


def create_subplots(
    nrows=1,
    ncols=1,
    panel_width=1.0,
    panel_height=1.0,
    wspace=0.12,
    hspace=None,
    **kwargs,
):
    """Figure with a grid of panels, in the project style.

    The figure is `ncols * panel_width` cells wide and `nrows * panel_height`
    cells high (one cell is `CELL_WIDTH_CM` x `CELL_HEIGHT_CM`) and is saved at
    exactly that size by `save_figure`, so figures with the same grid always
    have the same size. Labels, colorbars and legends are fitted inside by the
    constrained layout.

    Example: `fig, axes = create_subplots(1, 2, sharey=True)`.

    Args:
        nrows (int): Number of rows of panels.
        ncols (int): Number of columns of panels.
        panel_width (float): Width of each column, in cells.
        panel_height (float): Height of each row, in cells (e.g. smaller for
            stacked time series sharing the time axis).
        wspace (float): Horizontal gap between panel columns, as a fraction
            of the panel width (matplotlib default 0.02).
        hspace (float): Vertical gap between panel rows, as a fraction of the
            panel height; matplotlib default if omitted.
        **kwargs: Passed on to `matplotlib.pyplot.subplots` (e.g. `sharex`,
            `sharey`, `squeeze`).

    Returns:
        tuple[matplotlib.figure.Figure, Axes or numpy.ndarray]: As returned by
        `matplotlib.pyplot.subplots`.
    """
    setup_style()
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figure_size(ncols * panel_width, nrows * panel_height),
        layout="constrained",
        **kwargs,
    )
    _set_spacing(fig, wspace, hspace)
    fig._fixed_size = True
    return fig, axes


def shared_legend(fig, axes, **kwargs):
    """One legend for the whole figure, centred below all panels.

    The legend entries are taken from the first axis that has any; the
    per-axis legends are removed.

    Args:
        fig (matplotlib.figure.Figure): Figure (with constrained layout).
        axes (iterable of matplotlib.axes.Axes): Panels of the figure.
        **kwargs: Passed on to `Figure.legend` (e.g. `ncols`, `title`).

    Returns:
        matplotlib.legend.Legend: The figure legend.
    """
    axes = list(np.atleast_1d(axes).ravel())
    handles, labels = [], []
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            break
    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    kwargs.setdefault("loc", "outside lower center")
    kwargs.setdefault("handlelength", 1.5)
    kwargs.setdefault("columnspacing", 1.0)
    return fig.legend(handles, labels, **kwargs)


def panel_titles(axes, start=0):
    """Bold panel labels (a), (b), ... as axis titles, in reading order.

    Args:
        axes (iterable of matplotlib.axes.Axes): Panels, in label order.
        start (int): Index of the first letter (0 for "a").
    """
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.set_title(f"({chr(ord('a') + start + k)})", fontweight="bold")


def create_triangle_subplots(width=2.0, height=2.0):
    """Three panels as a triangle: two on top, one centred below.

    Args:
        width (float): Figure width in cells.
        height (float): Figure height in cells.

    Returns:
        tuple[matplotlib.figure.Figure, list[matplotlib.axes.Axes]]: The
        figure and its three axes (top left, top right, bottom).
    """
    fig = create_figure(width, height)
    grid = fig.add_gridspec(2, 4)
    axes = [
        fig.add_subplot(grid[0, 0:2]),
        fig.add_subplot(grid[0, 2:4]),
        fig.add_subplot(grid[1, 1:3]),
    ]
    return fig, axes


def legend_entry(label, kind="line", color="black", linestyle="-", marker="o", alpha=1.0):
    """Proxy artist for `figure_legend`, independent of what is drawn.

    Args:
        label (str): Legend label.
        kind (str): "line" (a line in `linestyle`), "patch" (a filled box)
            or "marker" (a dot or other `marker`, without line).
        color: Colour of the line, box or marker.
        linestyle (str): Line style of a "line".
        marker (str): Marker of a "marker".
        alpha (float): Opacity of a "patch".

    Returns:
        matplotlib.artist.Artist: The proxy artist, labelled.
    """
    if kind == "line":
        return Line2D([], [], color=color, linestyle=linestyle, label=label)
    if kind == "patch":
        return Patch(color=color, alpha=alpha, label=label)
    if kind == "marker":
        return Line2D(
            [], [], color=color, marker=marker, linestyle="none", markersize=9,
            markeredgecolor="black", markeredgewidth=0.5, label=label,
        )
    raise ValueError(f"unknown legend entry kind: {kind}")


def figure_legend(fig, entries, **kwargs):
    """Figure legend from explicit entries (see `legend_entry`).

    Use it when the legend explains a convention (line style = data source,
    colour = quantity, ...) rather than one curve per entry.

    Args:
        fig (matplotlib.figure.Figure): Figure (with constrained layout).
        entries (list): Artists from `legend_entry`.
        **kwargs: Passed on to `Figure.legend` (e.g. `ncols`, `title`,
            `loc`); centred below the panels, in one row, by default.

    Returns:
        matplotlib.legend.Legend: The figure legend.
    """
    kwargs.setdefault("loc", "outside lower center")
    kwargs.setdefault("ncols", len(entries))
    kwargs.setdefault("handlelength", 1.5)
    kwargs.setdefault("columnspacing", 1.0)
    return fig.legend(handles=entries, **kwargs)


def shared_colorbar(fig, axes, label=None):
    """One colorbar for several panels drawn on the same colour scale
    (e.g. heatmaps with equal `vmin`, `vmax` and `colorbar=False`).

    Args:
        fig (matplotlib.figure.Figure): Figure.
        axes (iterable of matplotlib.axes.Axes): Panels; the colour scale is
            taken from the first one.
        label (str): Colorbar label.

    Returns:
        matplotlib.colorbar.Colorbar: The colorbar.
    """
    axes = list(np.atleast_1d(axes).ravel())
    return fig.colorbar(axes[0].collections[0], ax=axes, pad=0.02, label=label)


def twin_axis(ax, left_color=None, right_color=None):
    """Second vertical axis on the right, sharing the horizontal axis.

    Ticks stay on their own side; with colours, each vertical axis (ticks,
    tick labels and label) takes the colour of its data.

    Args:
        ax (matplotlib.axes.Axes): Axis whose data use the left scale.
        left_color: Colour of the left vertical axis.
        right_color: Colour of the right vertical axis.

    Returns:
        matplotlib.axes.Axes: The right axis; draw into it with `ax=`.
    """
    twin = ax.twinx()
    ax.tick_params(axis="y", right=False)
    twin.tick_params(axis="y", left=False)
    for axis, color in [(ax, left_color), (twin, right_color)]:
        if color is not None:
            axis.tick_params(axis="y", colors=color)
            axis.yaxis.label.set_color(color)
    return twin


def share_ylim(axes):
    """Give all panels the union of their vertical ranges.

    Args:
        axes (iterable of matplotlib.axes.Axes): Panels.
    """
    axes = list(np.atleast_1d(axes).ravel())
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)


def zoom_window(ax, ax_zoom, xlim, pad=0.06):
    """Show a window of `ax` enlarged in `ax_zoom`, and mark it on `ax`.

    The vertical range is fitted to the curves of `ax_zoom` inside `xlim`;
    the window is outlined with a dashed box on `ax`, and the frame of
    `ax_zoom` is drawn in the same style, so the pair reads as one view.
    Draw the same curves into both axes first.

    Args:
        ax (matplotlib.axes.Axes): Full view.
        ax_zoom (matplotlib.axes.Axes): Enlarged view.
        xlim (tuple[float, float]): Horizontal range of the window.
        pad (float): Vertical margin, as a fraction of the data range.
    """
    low, high = np.inf, -np.inf
    for line in ax_zoom.get_lines():
        x, y = (np.asarray(v, dtype=float) for v in line.get_data())
        inside = (x >= xlim[0]) & (x <= xlim[1])
        if inside.any():
            low, high = min(low, y[inside].min()), max(high, y[inside].max())
    margin = pad * ((high - low) or 1.0)
    low, high = low - margin, high + margin

    style = {"edgecolor": "0.35", "linestyle": "--", "linewidth": 1.0}
    ax.add_patch(
        Rectangle((xlim[0], low), xlim[1] - xlim[0], high - low, fill=False, zorder=11, **style)
    )
    ax_zoom.set_xlim(*xlim)
    ax_zoom.set_ylim(low, high)
    for spine in ax_zoom.spines.values():
        spine.set_edgecolor(style["edgecolor"])
        spine.set_linestyle(style["linestyle"])
        spine.set_linewidth(style["linewidth"])


def save_figure(fig, path, close=False):
    """Save a figure, creating parent directories if needed.

    Args:
        fig (matplotlib.figure.Figure): Figure to save.
        path (str or pathlib.Path): Output file path.
        close (bool): Close the figure after saving (e.g. in loops that
            make many figures).
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Figures from `create_subplots` / `create_figure` keep their exact size;
    # others are cropped to their content ("savefig.bbox": "tight").
    if getattr(fig, "_fixed_size", False):
        fig.savefig(path, bbox_inches=fig.bbox_inches)
    else:
        fig.savefig(path)
    if close:
        plt.close(fig)
