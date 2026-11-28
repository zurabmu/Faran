from faran_visualizer.array import Array
from faran_visualizer.inputs import Types

from typing import Literal, NamedTuple, Sequence
from dataclasses import dataclass

from jaxtyping import Float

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
    """`size` is the dot diameter in screen points."""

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
"""Something rendered in the x-y plane. Its name is the name it has in the viewer, and
its label is the text of its legend entry."""


@dataclass(kw_only=True, frozen=True)
class VisualizationData:
    """A visualization description with its frames resolved, in the form a renderer
    encodes. It holds only the frames that the retention keeps, oldest first.
    Background renderings are rendered below the renderings of every frame. The legend
    has one entry per label, in the order the labels first appear."""

    time_step_size: float
    background_color: Color
    background: Sequence[Rendering]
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
        """What is shown at one step. Later renderings are rendered on top.

        Attributes:
            step: The number of the step, counted from the start of the run.
            samples: One sequence per chart, with the number of each chart line at
                this step, in the order of the chart's lines.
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
        title: str
        y_label: str
        scale: Types.Scale
        lines: "Sequence[VisualizationData.ChartLine]"

    @dataclass(kw_only=True, frozen=True)
    class LegendEntry:
        """A legend entry: a label, and the styles that draw its sample."""

        label: str
        styles: Sequence[LineStyle | DotStyle]
