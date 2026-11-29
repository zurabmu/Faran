from typing import Final, Sequence

from faran_visualizer.renderers.rerun.entities import entities
from faran_visualizer.renderers.rerun.scales import plotted_sample
from faran_visualizer.visualization import VisualizationData

import rerun as rr

DOTTED_STEP_SPACING: Final = 5
DOT_SIZE_PER_WIDTH: Final = 1.5


def log_chart_styles(stream: rr.RecordingStream, data: VisualizationData) -> None:
    for chart in data.charts:
        for index, line in enumerate(chart.lines):
            stream.log(
                entities.line(chart.id, index=index), style_of(line), static=True
            )


def log_samples(
    stream: rr.RecordingStream,
    data: VisualizationData,
    *,
    frame: VisualizationData.Frame,
) -> None:
    for chart, samples in zip(data.charts, frame.samples):
        log_chart_samples(stream, chart, samples=samples, step=frame.step)


def log_chart_samples(
    stream: rr.RecordingStream,
    chart: VisualizationData.Chart,
    *,
    samples: Sequence[float],
    step: int,
) -> None:
    for index, (line, sample) in enumerate(zip(chart.lines, samples)):
        if is_logged_at(step, line=line):
            log_sample(stream, chart=chart, index=index, sample=sample)


def log_sample(
    stream: rr.RecordingStream,
    *,
    chart: VisualizationData.Chart,
    index: int,
    sample: float,
) -> None:
    stream.log(
        entities.line(chart.id, index=index),
        rr.Scalars(plotted_sample(sample, chart=chart)),
    )


def style_of(line: VisualizationData.ChartLine) -> rr.SeriesLines | rr.SeriesPoints:
    match line.style.pattern:
        case "solid":
            return rr.SeriesLines(
                colors=tuple(line.style.color),
                widths=line.style.width,
                names=line.name,
            )
        case "dashed" | "dotted":
            return rr.SeriesPoints(
                colors=tuple(line.style.color),
                markers="circle",
                marker_sizes=line.style.width * DOT_SIZE_PER_WIDTH,
                names=line.name,
            )


def is_logged_at(step: int, *, line: VisualizationData.ChartLine) -> bool:
    match line.style.pattern:
        case "solid":
            return True
        case "dashed" | "dotted":
            return step % DOTTED_STEP_SPACING == 0
