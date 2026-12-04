from typing import Final, Sequence, cast
import math

import msgspec
import numpy as np
from faran_visualizer.array import Array
from faran_visualizer.inputs import Types

from faran_visualizer.visualization import (
    VisualizationData,
    Color,
    Dots,
    FittedRegion,
    FixedRegion,
    Region,
    DotStyle,
    LinePattern,
    Lines,
    LineStyle,
    Points,
    Rendering,
)

DECIMALS: Final = 3
SIGNIFICANT_DIGITS: Final = 6
LINE_END: Final = "\n"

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


class ChartJson(msgspec.Struct, rename="camel", omit_defaults=True):
    id: str
    title: str
    y_label: str
    scale: Types.Scale
    lines: list[ChartLineJson]
    group: str | None = None


class FittedRegionJson(msgspec.Struct, tag_field="kind", tag="fitted"):
    pass


class FixedRegionJson(msgspec.Struct, tag_field="kind", tag="fixed"):
    left: float
    bottom: float
    right: float
    top: float


class DataJson(msgspec.Struct, rename="camel"):
    time_step_size: float
    background_color: ColorJson
    background: list[LinesJson | DotsJson]
    region: FittedRegionJson | FixedRegionJson
    charts: list[ChartJson]
    legend: list[LegendEntryJson]


def data_lines(data: VisualizationData) -> str:
    """Returns the visualization data in the form that the canvas engine renders."""
    return "".join([data_line(data), *(frame_line(it) for it in data.frames)])


def data_line(data: VisualizationData) -> str:
    """Returns the visualization data without its frames, as one line."""
    return line_of(
        DataJson(
            time_step_size=data.time_step_size,
            background_color=color_of(data.background_color),
            background=renderings_of(data.background),
            region=region_of(data.region),
            charts=[chart_of(chart) for chart in data.charts],
            legend=[entry_of(entry) for entry in data.legend],
        )
    )


def frame_line(frame: VisualizationData.Frame) -> str:
    """Returns one frame as one JSON line."""
    return line_of(frame_of(frame))


class SavedStepJson(msgspec.Struct):
    step: int


def steps_in(lines: str) -> list[int]:
    _, *frames = lines.splitlines()
    return [msgspec.json.decode(frame, type=SavedStepJson).step for frame in frames]


def frame_json(frame: VisualizationData.Frame) -> str:
    """Returns one frame in the JSON form that the canvas engine draws."""
    return encoded(frame_of(frame))


def line_of(value: msgspec.Struct) -> str:
    return encoded(value) + LINE_END


def encoded(value: msgspec.Struct) -> str:
    return msgspec.json.encode(value).decode()


def frame_of(frame: VisualizationData.Frame) -> FrameJson:
    return FrameJson(
        step=frame.step,
        renderings=renderings_of(frame.renderings),
        info=[row_of(row) for row in frame.info],
        samples=[significant_samples(samples) for samples in frame.samples],
    )


def renderings_of(renderings: Sequence[Rendering]) -> list[LinesJson | DotsJson]:
    return [rendering_of(rendering) for rendering in renderings]


def rendering_of(rendering: Rendering) -> LinesJson | DotsJson:
    match rendering:
        case Lines(name=name, strips=strips, style=style):
            return LinesJson(
                name=name,
                strips=[points_of(strip) for strip in strips],
                style=line_style_of(style),
            )
        case Dots(name=name, positions=positions, style=style):
            return DotsJson(
                name=name,
                positions=points_of(positions),
                style=DotStyleJson(color=color_of(style.color), size=style.size),
            )


def region_of(region: Region) -> FittedRegionJson | FixedRegionJson:
    match region:
        case FittedRegion():
            return FittedRegionJson()
        case FixedRegion(left=left, bottom=bottom, right=right, top=top):
            return FixedRegionJson(left=left, bottom=bottom, right=right, top=top)


def entry_of(entry: VisualizationData.LegendEntry) -> LegendEntryJson:
    return LegendEntryJson(
        label=entry.label, marks=[mark_of(style) for style in entry.styles]
    )


def mark_of(style: LineStyle | DotStyle) -> LineMarkJson | DotMarkJson:
    match style:
        case LineStyle(color=color, width=width, pattern=pattern):
            return LineMarkJson(color=color_of(color), width=width, pattern=pattern)
        case DotStyle(color=color, size=size):
            return DotMarkJson(color=color_of(color), size=size)


def row_of(row: VisualizationData.InfoRow) -> RowJson:
    return RowJson(label=row.label, value=finite(row.value), unit=row.unit or "")


def chart_of(chart: VisualizationData.Chart) -> ChartJson:
    return ChartJson(
        id=chart.id,
        group=chart.group,
        title=chart.title,
        y_label=chart.y_label,
        scale=chart.scale,
        lines=[
            ChartLineJson(name=line.name, style=line_style_of(line.style))
            for line in chart.lines
        ],
    )


def line_style_of(style: LineStyle) -> LineStyleJson:
    return LineStyleJson(
        color=color_of(style.color), width=style.width, pattern=style.pattern
    )


def points_of(points: Points) -> PointsJson:
    return cast(PointsJson, rounded(points).tolist())


def significant_samples(samples: Sequence[float]) -> list[float]:
    # NOTE: Chart samples keep significant digits instead of decimals, so that small
    # samples on a log scale stay above zero.
    array = checked_finite(np.asarray(samples, dtype=float))
    return [float(f"{sample:.{SIGNIFICANT_DIGITS}g}") for sample in array.tolist()]


def rounded(values: Array) -> Array:
    return checked_finite(np.round(np.asarray(values, dtype=float), DECIMALS))


def checked_finite(array: Array) -> Array:
    assert np.all(np.isfinite(array)), (
        "Expected every coordinate and value of the visualization data to be finite, "
        f"but found {array[~np.isfinite(array)][:3].tolist()}."
    )
    return array


def finite(value: float) -> float:
    assert math.isfinite(value), (
        f"Expected every info value of the visualization data to be finite, but found {value}."
    )
    return value


def color_of(color: Color) -> ColorJson:
    return (color.red, color.green, color.blue, color.alpha)
