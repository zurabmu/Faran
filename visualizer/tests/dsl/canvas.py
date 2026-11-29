from typing import Final, Sequence
from urllib.parse import urljoin
from urllib.request import urlopen
import re

from faran_visualizer import (
    Color,
    Dots,
    DotStyle,
    LinePattern,
    Lines,
    LineStyle,
    Rendering,
    Types,
    VisualizationData,
)

import msgspec
import numpy as np

EVENTS_PATH: Final = "events"
READ_TIMEOUT: Final = 5.0
EMBEDDED_VISUALIZATION: Final = re.compile(
    r'<script type="text/plain" id="visualization-data">(.*?)</script>', re.S
)
SERVED_EVENT: Final = re.compile(r"event: (\w+)\ndata: (.*)")

type ColorJson = tuple[int, int, int, int]
type PointsJson = list[list[float]]


class LineStyleJson(msgspec.Struct):
    color: ColorJson
    width: float
    pattern: LinePattern


class DotStyleJson(msgspec.Struct):
    color: ColorJson
    size: float


class LinesJson(msgspec.Struct, tag_field="kind", tag="lines"):
    name: str
    strips: list[PointsJson]
    style: LineStyleJson


class DotsJson(msgspec.Struct, tag_field="kind", tag="dots"):
    name: str
    positions: PointsJson
    style: DotStyleJson


class RowJson(msgspec.Struct):
    label: str
    value: float
    unit: str


class FrameJson(msgspec.Struct):
    step: int
    renderings: list[LinesJson | DotsJson]
    info: list[RowJson]
    samples: list[list[float]]


class LineMarkJson(msgspec.Struct, tag_field="kind", tag="line"):
    color: ColorJson
    width: float
    pattern: LinePattern


class DotMarkJson(msgspec.Struct, tag_field="kind", tag="dot"):
    color: ColorJson
    size: float


class LegendEntryJson(msgspec.Struct):
    label: str
    marks: list[LineMarkJson | DotMarkJson]


class ChartLineJson(msgspec.Struct):
    name: str
    style: LineStyleJson


class ChartJson(msgspec.Struct, rename="camel"):
    id: str
    title: str
    y_label: str
    scale: Types.Scale
    lines: list[ChartLineJson]


class DataJson(msgspec.Struct, rename="camel"):
    time_step_size: float
    background_color: ColorJson
    background: list[LinesJson | DotsJson]
    charts: list[ChartJson]
    legend: list[LegendEntryJson]


class canvas:
    """Decodes what the canvas renderer encodes, for the round-trip tests of the
    encoding. Renderings are decoded without labels, since the encoding has none."""

    @staticmethod
    def visualization(contents: str) -> VisualizationData:
        """Returns the visualization data of a saved canvas visualization."""
        data, *frames = contents.splitlines()
        decoded = msgspec.json.decode(data, type=DataJson)
        return VisualizationData(
            time_step_size=decoded.time_step_size,
            background_color=Color(*decoded.background_color),
            background=renderings_from(decoded.background),
            charts=[chart_from(chart) for chart in decoded.charts],
            legend=[entry_from(entry) for entry in decoded.legend],
            frames=[canvas.frame(frame) for frame in frames],
        )

    @staticmethod
    def page_visualization(page: str) -> VisualizationData:
        """Returns the visualization data that a page of the canvas renderer embeds."""
        match = EMBEDDED_VISUALIZATION.search(page)
        assert match is not None, "Expected the page to embed a visualization."
        return canvas.visualization(match.group(1).replace(r"<\/", "</"))

    @staticmethod
    def served_visualization(page_url: str) -> VisualizationData:
        """Returns the visualization data that the live canvas viewer at `page_url`
        serves, read the way its page reads it."""
        with urlopen(urljoin(page_url, EVENTS_PATH), timeout=READ_TIMEOUT) as response:
            events = response.read().decode("utf-8")
        parts = [data for name, data in SERVED_EVENT.findall(events) if name != "end"]
        return canvas.visualization("\n".join(parts))

    @staticmethod
    def frame(encoded: str) -> VisualizationData.Frame:
        """Returns one frame that the canvas renderer encoded."""
        decoded = msgspec.json.decode(encoded, type=FrameJson)
        return VisualizationData.Frame(
            step=decoded.step,
            renderings=renderings_from(decoded.renderings),
            info=[
                VisualizationData.InfoRow(
                    label=row.label, value=row.value, unit=row.unit
                )
                for row in decoded.info
            ],
            samples=decoded.samples,
        )


def renderings_from(renderings: Sequence[LinesJson | DotsJson]) -> list[Rendering]:
    return [rendering_from(rendering) for rendering in renderings]


def rendering_from(rendering: LinesJson | DotsJson) -> Rendering:
    match rendering:
        case LinesJson(name=name, strips=strips, style=style):
            return Lines(
                name=name,
                label="",
                strips=[np.array(strip) for strip in strips],
                style=line_style_from(style),
            )
        case DotsJson(name=name, positions=positions, style=style):
            return Dots(
                name=name,
                label="",
                positions=np.array(positions),
                style=DotStyle(color=Color(*style.color), size=style.size),
            )


def chart_from(chart: ChartJson) -> VisualizationData.Chart:
    return VisualizationData.Chart(
        id=chart.id,
        title=chart.title,
        y_label=chart.y_label,
        scale=chart.scale,
        lines=[
            VisualizationData.ChartLine(
                name=line.name, style=line_style_from(line.style)
            )
            for line in chart.lines
        ],
    )


def entry_from(entry: LegendEntryJson) -> VisualizationData.LegendEntry:
    return VisualizationData.LegendEntry(
        label=entry.label, styles=[style_from(mark) for mark in entry.marks]
    )


def style_from(mark: LineMarkJson | DotMarkJson) -> LineStyle | DotStyle:
    match mark:
        case LineMarkJson(color=color, width=width, pattern=pattern):
            return LineStyle(color=Color(*color), width=width, pattern=pattern)
        case DotMarkJson(color=color, size=size):
            return DotStyle(color=Color(*color), size=size)


def line_style_from(style: LineStyleJson) -> LineStyle:
    return LineStyle(
        color=Color(*style.color), width=style.width, pattern=style.pattern
    )
