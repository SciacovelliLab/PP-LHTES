"""Postprocessing: every file the code writes or reads back, and the plots.

- `save_results`: simulation results and generic series / sweeps as CSV,
- `cycle_io`: the surrogate training cycles (generated inputs, simulated
  cycles) and their dataset directories,
- `performance_metrics`, `error_metrics`: charging time, and errors of
  predicted against reference trajectories,
- plot types, layout helpers and `save_figure`.

Nothing here depends on the physics model or the surrogate: functions take
plain arrays (or objects that carry them, such as a `SimulationResult`).

The plot types (`xy_plot`, `band_plot`, `scatter_plot`, `bar_plot`,
`box_plot`, `heatmap_plot`, `contour_plot`) and the layout helpers are
general: they know nothing about the studies. The scripts in main/ build
their figures from them with the data they compute.
"""

from .save_results import (
    save_pcm_result,
    save_htf_result,
    save_soc_result,
    save_time_series,
    load_time_series,
    save_sweep_result,
    load_sweep_result,
)
from .cycle_io import (
    CYCLE_DATA_COLUMNS,
    CYCLE_META_COLUMNS,
    CYCLE_OUTPUT_COLUMNS,
    load_cycles,
    read_cycle,
    read_split,
    read_splits,
    save_cycle_data,
    save_cycle_metadata,
    save_cycles,
)
from .performance_metrics import time_to_threshold
from .error_metrics import compute_metrics, cycle_metrics, direction_violation_rate
from .style import setup_style, colors, CM_TO_IN, WIDTH_CM, HEIGHT_CM
from .helpers import (
    label_axes,
    figure_size,
    create_figure,
    create_subplots,
    create_triangle_subplots,
    shared_legend,
    legend_entry,
    figure_legend,
    shared_colorbar,
    twin_axis,
    share_ylim,
    panel_titles,
    zoom_window,
    save_figure,
)
from .xy_plot import xy_plot
from .band_plot import band_plot
from .scatter_plot import scatter_plot
from .bar_plot import bar_plot
from .box_plot import box_plot
from .heatmap_plot import heatmap_plot
from .contour_plot import contour_plot

__all__ = [
    "save_pcm_result",
    "save_htf_result",
    "save_soc_result",
    "save_time_series",
    "load_time_series",
    "save_sweep_result",
    "load_sweep_result",
    "save_figure",
    "CYCLE_DATA_COLUMNS",
    "CYCLE_META_COLUMNS",
    "CYCLE_OUTPUT_COLUMNS",
    "load_cycles",
    "read_cycle",
    "read_split",
    "read_splits",
    "save_cycle_data",
    "save_cycle_metadata",
    "save_cycles",
    "time_to_threshold",
    "compute_metrics",
    "cycle_metrics",
    "direction_violation_rate",
    "setup_style",
    "colors",
    "CM_TO_IN",
    "WIDTH_CM",
    "HEIGHT_CM",
    "label_axes",
    "figure_size",
    "create_figure",
    "create_subplots",
    "create_triangle_subplots",
    "shared_legend",
    "legend_entry",
    "figure_legend",
    "shared_colorbar",
    "twin_axis",
    "share_ylim",
    "panel_titles",
    "zoom_window",
    "xy_plot",
    "band_plot",
    "scatter_plot",
    "bar_plot",
    "box_plot",
    "heatmap_plot",
    "contour_plot",
]
