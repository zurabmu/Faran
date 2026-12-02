from typing import Mapping, NamedTuple, Sequence

from faran_visualizer.inputs import Plot, Plots, plots_in
from faran_visualizer.visualization.colors import color, line_color
from faran_visualizer.visualization.data import Color, LineStyle, VisualizationData
from faran_visualizer.visualization.description import VisualizationDescription
from faran_visualizer.visualization.styles import styles
from faran_visualizer.theme import Theme

import numpy as np


class ChartEntry(NamedTuple):
    entry: Plot | Plot.Chart
    group: str | None


def charts_from(plots: Plots, *, theme: Theme) -> list[VisualizationData.Chart]:
    """Returns the charts of the plots: a plot gets a chart of its own, and a
    `Plot.Chart` renders all of its plots in one chart. When a plot is in a
    `Plot.Group`, the `group` of the chart of the plot is the name of the group. Lines
    and bands that have no color are drawn in the colors of the theme."""
    return [
        chart_of(entry, chart_id=str(index), group=group, theme=theme)
        for index, (entry, group) in enumerate(chart_entries(plots))
    ]


def samples_of(
    plots: Plots, *, frame: VisualizationDescription.Frame, step: int
) -> list[list[float]]:
    """Returns the samples of the frame for each chart, in the order of each chart's lines
    in `charts_from`."""
    return [
        [
            sample
            for plot in plots_in(entry)
            for sample in plot_samples_of(plot, frame=frame, step=step)
        ]
        for entry, _ in chart_entries(plots)
    ]


def chart_entries(plots: Plots) -> list[ChartEntry]:
    return [chart_entry for entry in plots for chart_entry in entries_of(entry)]


def entries_of(entry: Plot | Plot.Chart | Plot.Group) -> list[ChartEntry]:
    match entry:
        case Plot.Group(name=name, plots=plots):
            return [ChartEntry(entry=plot, group=name) for plot in plots]
        case Plot() | Plot.Chart():
            return [ChartEntry(entry=entry, group=None)]


def chart_of(
    entry: Plot | Plot.Chart, *, chart_id: str, group: str | None, theme: Theme
) -> VisualizationData.Chart:
    plots = plots_in(entry)
    line_offsets = np.cumsum([0, *(len(plot.lines) for plot in plots)])
    return VisualizationData.Chart(
        id=chart_id,
        group=group,
        title=entry.name,
        y_label=axis_label(entry.name, unit=entry.unit),
        scale=entry.scale,
        lines=[
            line
            for plot, offset in zip(plots, line_offsets)
            for line in lines_of(plot, line_offset=int(offset), theme=theme)
        ],
    )


def lines_of(
    plot: Plot, *, line_offset: int, theme: Theme
) -> list[VisualizationData.ChartLine]:
    guide_color = line_color(
        plot.lines[0].color if plot.lines else None,
        index=line_offset,
        palette=theme.lines,
    )
    return [
        *(
            VisualizationData.ChartLine(
                name=line.label,
                style=LineStyle(
                    color=line_color(
                        line.color, index=line_offset + index, palette=theme.lines
                    ),
                    width=styles.line_width,
                ),
            )
            for index, line in enumerate(plot.lines)
        ),
        *(bound_line(bound, color=guide_color) for bound in plot.bounds),
        *(line for band in plot.bands for line in band_lines(band, theme=theme)),
    ]


def plot_samples_of(
    plot: Plot, *, frame: VisualizationDescription.Frame, step: int
) -> list[float]:
    return [
        *(sample_of(line, samples=frame.lines, step=step) for line in plot.lines),
        *(sample_of(bound, samples=frame.bounds, step=step) for bound in plot.bounds),
        *(
            sample
            for band in plot.bands
            for sample in sample_of(band, samples=frame.bands, step=step)
        ),
    ]


def sample_of[P: Plot.Line | Plot.Bound | Plot.Band, S](
    part: P, *, samples: Mapping[P, S], step: int
) -> S:
    assert part in samples, (
        f"Expected the frame of step {step} to hold a sample for '{part.label}', "
        f"but it holds samples only for {[it.label for it in samples]}."
    )
    return samples[part]


def bound_line(bound: Plot.Bound, *, color: Color) -> VisualizationData.ChartLine:
    return VisualizationData.ChartLine(
        name=bound.label,
        style=LineStyle(color=color, width=styles.guide_width, pattern="dotted"),
    )


def band_lines(
    band: Plot.Band, *, theme: Theme
) -> Sequence[VisualizationData.ChartLine]:
    style = LineStyle(
        color=color(
            band.color if band.color is not None else theme.bands,
            alpha=styles.band_alpha,
        ),
        width=styles.guide_width,
    )
    return [
        VisualizationData.ChartLine(name=band.lower_name, style=style),
        VisualizationData.ChartLine(name=band.upper_name, style=style),
    ]


def axis_label(name: str, *, unit: str | None) -> str:
    return name if unit is None else f"{name} ({unit})"
