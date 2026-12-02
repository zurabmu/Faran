from faran_visualizer.array import Array

from typing import Literal, Sequence
from dataclasses import dataclass

from jaxtyping import Float


class Types:
    type Vehicle = Literal["triangle", "car", "circle"]
    type ObstacleShape = Literal["rectangle", "circle"]
    type Scale = Literal["linear", "log"]
    type Marking = Literal["solid", "dashed", "none"]


@dataclass(kw_only=True, frozen=True, eq=False)
class Plot:
    """A time series plot shown next to the scene.

    Keep the plot object to refer to the plot later. Two plots are the same plot only
    if they are the same object, and the same holds for the parts of a plot.

    Attributes:
        name: The title of the plot.
        lines: The lines of the plot.
        bands: Ranges between a lower and an upper line.
        bounds: Limits shown as guide lines.
        unit: The unit of the samples, shown on the y axis.
        scale: Whether the y axis is linear or logarithmic.
    """

    name: str
    lines: "Sequence[Plot.Line]" = ()
    bands: "Sequence[Plot.Band]" = ()
    bounds: "Sequence[Plot.Bound]" = ()
    unit: str | None = None
    scale: Types.Scale = "linear"

    @dataclass(kw_only=True, frozen=True, eq=False)
    class Chart:
        """Plots rendered together in one chart, with one y axis. The unit and scale of
        the chart apply to all of its plots.

        Attributes:
            name: The title of the chart.
            plots: The plots rendered in the chart.
            unit: The unit of the samples, shown on the y axis.
            scale: Whether the y axis is linear or logarithmic.
        """

        name: str
        plots: "Sequence[Plot]"
        unit: str | None = None
        scale: Types.Scale = "linear"

    @dataclass(kw_only=True, frozen=True, eq=False)
    class Group:
        """Plots shown together with separate y axes.

        Attributes:
            name: The heading shown above the plots of the group.
            plots: The plots of the group. Each plot gets a chart of its own, and the
                plots of a `Plot.Chart` share one chart.
        """

        name: str
        plots: "Sequence[Plot | Plot.Chart]"

    @dataclass(frozen=True, eq=False)
    class Line:
        label: str
        color: str | None = None

    @dataclass(frozen=True, eq=False)
    class Band:
        """A range between a lower and an upper line.

        Attributes:
            label: The name of the band.
            lower_label: The name of the lower line in the legend, or
                `"<label> (lower)"` if not given.
            upper_label: The name of the upper line in the legend, or
                `"<label> (upper)"` if not given.
            color: The color of both lines.
        """

        label: str
        lower_label: str | None = None
        upper_label: str | None = None
        color: str | None = None

        @property
        def lower_name(self) -> str:
            """The name of the lower line in the legend."""
            return (
                self.lower_label
                if self.lower_label is not None
                else f"{self.label} (lower)"
            )

        @property
        def upper_name(self) -> str:
            """The name of the upper line in the legend."""
            return (
                self.upper_label
                if self.upper_label is not None
                else f"{self.label} (upper)"
            )

    @dataclass(frozen=True, eq=False)
    class Bound:
        """A limit shown as a guide line."""

        label: str


type Plots = Sequence[Plot | Plot.Chart | Plot.Group]
"""Plots shown next to the scene: single plots, charts of several plots, and groups of
plots."""


def plots_in(entry: Plot | Plot.Chart) -> Sequence[Plot]:
    """Returns the plots of a chart, or the plot itself."""
    match entry:
        case Plot.Chart():
            return entry.plots
        case Plot():
            return [entry]


class Road:
    @dataclass(kw_only=True, frozen=True)
    class Lane:
        x: Float[Array, " T"]
        y: Float[Array, " T"]
        boundaries: tuple[float, float]
        markings: tuple[Types.Marking, Types.Marking] = ("none", "none")

        def __post_init__(self) -> None:
            assert len(self.x) == len(self.y), (
                f"Lane x and y must have the same length. "
                f"Got {len(self.x)} (x) and {len(self.y)} (y)."
            )
            assert (
                width := (left := self.boundaries[0]) + (right := self.boundaries[1])
            ) > 0, (
                f"The width of the lane must be positive. Got {left} (left) + {right} (right) <= {width} (width)."
            )

    @dataclass(kw_only=True, frozen=True)
    class Network:
        lanes: Sequence["Road.Lane"]

        @staticmethod
        def empty() -> "Road.Network":
            return Road.Network(lanes=[])
