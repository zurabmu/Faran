from typing import Sequence

import msgspec
import numpy as np
from faran.types import NumPyTime

from faran_visualizer.renderers.canvas.encoding import (
    ChartJson,
    ColorJson,
    DataJson,
    DotMarkJson,
    DotsJson,
    FittedRegionJson,
    FixedRegionJson,
    FrameJson,
    LegendEntryJson,
    LineMarkJson,
    LinesJson,
    LineStyleJson,
)
from faran_visualizer.visualization import (
    Color,
    Dots,
    DotStyle,
    FittedRegion,
    FixedRegion,
    Lines,
    LineStyle,
    Region,
    Rendering,
    VisualizationData,
)


def data_from_lines(lines: str) -> VisualizationData:
    return data_from_parts(lines.splitlines())


def data_from_parts(parts: Sequence[str]) -> VisualizationData:
    data, *frames = parts
    decoded = msgspec.json.decode(data, type=DataJson)
    return VisualizationData(
        time=NumPyTime.create(step_size=decoded.time_step_size),
        background_color=color_from(decoded.background_color),
        background=renderings_from(decoded.background),
        region=region_from(decoded.region),
        charts=[chart_from(chart) for chart in decoded.charts],
        legend=[entry_from(entry) for entry in decoded.legend],
        frames=[frame_from(frame) for frame in frames],
    )


def frame_from(encoded: str) -> VisualizationData.Frame:
    decoded = msgspec.json.decode(encoded, type=FrameJson)
    return VisualizationData.Frame(
        step=decoded.step,
        renderings=renderings_from(decoded.renderings),
        info=[
            VisualizationData.InfoRow(label=row.label, value=row.value, unit=row.unit)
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
                style=DotStyle(color=color_from(style.color), size=style.size),
            )


def region_from(region: FittedRegionJson | FixedRegionJson) -> Region:
    match region:
        case FittedRegionJson():
            return FittedRegion()
        case FixedRegionJson(left=left, bottom=bottom, right=right, top=top):
            return FixedRegion(left=left, bottom=bottom, right=right, top=top)


def chart_from(chart: ChartJson) -> VisualizationData.Chart:
    return VisualizationData.Chart(
        id=chart.id,
        group=chart.group,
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
            return LineStyle(color=color_from(color), width=width, pattern=pattern)
        case DotMarkJson(color=color, size=size):
            return DotStyle(color=color_from(color), size=size)


def line_style_from(style: LineStyleJson) -> LineStyle:
    return LineStyle(
        color=color_from(style.color), width=style.width, pattern=style.pattern
    )


def color_from(color: ColorJson) -> Color:
    return Color(*color)
