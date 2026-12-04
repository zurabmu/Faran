from dataclasses import dataclass

from faran_visualizer import (
    Info,
    Plot,
    VisualizationData,
    Color,
    Dots,
    DotStyle,
    Lines,
    LineStyle,
    Region,
    Rendering,
)

import numpy as np


@dataclass(frozen=True)
class Visualization:
    """Looks up what a visualizer hands to its renderer, by the names a user sees."""

    data: VisualizationData

    def lines(self, *, at: str, step: int) -> list[list[list[float]]]:
        """Returns the strips of the named rendering at the step."""
        lines = self._rendering(at, step=step)
        assert isinstance(lines, Lines), f"Expected {at} to render lines, got {lines}."
        return [np.asarray(strip).tolist() for strip in lines.strips]

    def line_style(self, *, at: str, step: int) -> LineStyle:
        """Returns the style of the named rendering of lines at the step."""
        lines = self._rendering(at, step=step)
        assert isinstance(lines, Lines), f"Expected {at} to render lines, got {lines}."
        return lines.style

    def dots(self, *, at: str, step: int) -> list[list[float]]:
        """Returns the positions of the named rendering at the step."""
        dots = self._rendering(at, step=step)
        assert isinstance(dots, Dots), f"Expected {at} to render dots, got {dots}."
        return np.asarray(dots.positions).tolist()

    def samples(self, *, of: Plot.Line | Plot.Bound) -> list[float]:
        """Returns the sample of the plot line or bound at each step."""
        return self.plot_line(at=of.label)

    def band_samples(self, *, of: Plot.Band) -> tuple[list[float], list[float]]:
        """Returns the lower and the upper sample of the band at each step."""
        return self.plot_line(at=of.lower_name), self.plot_line(at=of.upper_name)

    def plot_line(self, *, at: str) -> list[float]:
        """Returns the sample of the plot line with the name in its legend at each step."""
        chart = self.data.charts.index(self._chart_of(at))
        line = [line.name for line in self.data.charts[chart].lines].index(at)
        return [float(frame.samples[chart][line]) for frame in self.data.frames]

    def steps(self) -> list[int]:
        """Returns the steps of the frames, in order."""
        return [frame.step for frame in self.data.frames]

    def plot_of(self, *, line: Plot.Line) -> str:
        """Returns the plot that the line is rendered in, which is the same for lines
        rendered together."""
        return self._chart_of(line.label).id

    def group_of(self, *, line: Plot.Line) -> str | None:
        """Returns the name of the group that the plot of the line is shown in, or None
        when the plot is outside a group."""
        return self._chart_of(line.label).group

    def plot_line_names(self) -> list[str]:
        """Returns the legend names of every plot line, sorted."""
        return sorted(line.name for chart in self.data.charts for line in chart.lines)

    def color_of(self, *, at: str, step: int) -> str:
        """Returns the color of the named rendering at the step, as `#rrggbbaa`."""
        rendering = self._rendering(at, step=step)
        return hex_of(rendering.style.color)

    def plot_line_color(self, *, at: str) -> str:
        """Returns the color of the plot line with the name in its legend, as
        `#rrggbbaa`."""
        return hex_of(self._plot_line(at).style.color)

    def background_color(self) -> str:
        """Returns the color behind the scene and the charts, as `#rrggbbaa`."""
        return hex_of(self.data.background_color)

    def region(self) -> Region:
        return self.data.region

    def info(self, *, of: Info, step: int) -> float:
        """Returns the sample of the info row at the step."""
        (row,) = [row for row in self.data.frames[step].info if row.label == of.label]
        return row.value

    def legend(self) -> list[str]:
        """Returns the labels of the legend entries, in legend order."""
        return [entry.label for entry in self.data.legend]

    def legend_sample(self, *, at: str) -> list[str]:
        """Returns how the sample of the labeled legend entry is drawn, one
        description per style, such as `dashed line #ff0000ff` or `dot #ff0000ff`."""
        return [description_of(style) for style in self._legend_entry(at).styles]

    def _legend_entry(self, label: str) -> VisualizationData.LegendEntry:
        (entry,) = [entry for entry in self.data.legend if entry.label == label]
        return entry

    def _rendering(self, name: str, *, step: int) -> Rendering:
        matches = [
            rendering
            for rendering in [
                *self.data.background,
                *self.data.frames[step].renderings,
            ]
            if rendering.name == name
        ]
        assert len(matches) == 1, (
            f"Expected one rendering named {name} at step {step}, found {len(matches)}."
        )
        return matches[0]

    def _plot_line(self, name: str) -> VisualizationData.ChartLine:
        (line,) = [line for line in self._chart_of(name).lines if line.name == name]
        return line

    def _chart_of(self, name: str) -> VisualizationData.Chart:
        matches = [
            chart
            for chart in self.data.charts
            if any(line.name == name for line in chart.lines)
        ]
        assert len(matches) == 1, (
            f"Expected one plot with a line named {name}, found {len(matches)}."
        )
        return matches[0]


def hex_of(color: Color) -> str:
    return "#" + "".join(f"{channel:02x}" for channel in color)


def description_of(style: LineStyle | DotStyle) -> str:
    match style:
        case LineStyle(color=color, pattern=pattern):
            return f"{pattern} line {hex_of(color)}"
        case DotStyle(color=color):
            return f"dot {hex_of(color)}"
