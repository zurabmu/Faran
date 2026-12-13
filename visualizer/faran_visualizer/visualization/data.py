from faran_visualizer.array import Array
from faran_visualizer.inputs import Types

from typing import Literal, NamedTuple, Sequence
from dataclasses import dataclass

from jaxtyping import Float

from faran_visualizer.visualization.region import Region

from faran.types import Time

type Points = Float[Array, "N 2"]
"""An (N, 2) array of x-y points."""

type LinePattern = Literal["solid", "dashed", "dotted"]


class Color(NamedTuple):
    red: int
    green: int
    blue: int
    alpha: int


@dataclass(kw_only=True, frozen=True)
class LineStyle:
    """`width` is in screen points."""

    color: Color
    width: float
    pattern: LinePattern = "solid"


@dataclass(kw_only=True, frozen=True)
class DotStyle:
    """`size` is the diameter of each dot, in screen points."""

    color: Color
    size: float


@dataclass(kw_only=True, frozen=True)
class Lines:
    name: str
    label: str
    strips: Sequence[Points]
    style: LineStyle


@dataclass(kw_only=True, frozen=True)
class Dots:
    name: str
    label: str
    positions: Points
    style: DotStyle


type Rendering = Lines | Dots
"""Something rendered in the x-y plane. A rendering is named `name` in the viewer and
appears in the legend as `label`."""


@dataclass(kw_only=True, frozen=True)
class VisualizationData:
    """A visualization description with resolved frames, in the form that a renderer
    encodes."""

    time: Time
    background_color: Color
    background: Sequence[Rendering]
    region: Region
    charts: "Sequence[VisualizationData.Chart]"
    legend: "Sequence[VisualizationData.LegendEntry]"
    frames: "Sequence[VisualizationData.Frame]"

    class InfoRow(NamedTuple):
        """A row of the info table at one step."""

        label: str
        value: float
        unit: str | None

    @dataclass(kw_only=True, frozen=True)
    class Frame:
        """What is shown at one step. Later renderings are rendered above earlier
        renderings.

        Attributes:
            step: The number of the step, counted from the start of the run.
            samples: One sequence per chart. Each sequence contains the sample of each
                line of the chart at the step, in the order of the lines of the chart.
        """

        step: int
        renderings: Sequence[Rendering]
        info: "Sequence[VisualizationData.InfoRow]"
        samples: Sequence[Sequence[float]]

    @dataclass(kw_only=True, frozen=True)
    class ChartLine:
        name: str
        style: LineStyle

    @dataclass(kw_only=True, frozen=True)
    class Chart:
        id: str
        group: str | None
        title: str
        y_label: str
        scale: Types.Scale
        lines: "Sequence[VisualizationData.ChartLine]"

    @dataclass(kw_only=True, frozen=True)
    class LegendEntry:
        """An entry of the legend. The sample next to `label` is drawn in each style of
        `styles`."""

        label: str
        styles: Sequence[LineStyle | DotStyle]
