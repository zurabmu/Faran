from typing import AsyncIterator, Mapping, Protocol, Sequence
from dataclasses import dataclass, field

from faran_visualizer.inputs import Plot, Plots
from faran_visualizer.visualization.colors import color as color_from
from faran_visualizer.visualization.data import (
    DotStyle,
    Dots,
    Rendering,
    LinePattern,
    Lines,
    LineStyle,
    Points,
)
from faran_visualizer.visualization.region import Region, region
from faran_visualizer.visualization.retention import FrameRetention, default_retention

from faran.types import Time


class render:
    @staticmethod
    def lines(
        *,
        name: str,
        label: str,
        strips: Sequence[Points],
        color: str,
        width: float = 2.0,
        pattern: LinePattern = "solid",
    ) -> Rendering:
        """Returns a rendering of a polyline through the points of each strip. `width`
        is in screen points. `label` is the text of the legend entry, and renderings
        with the same label appear in one legend entry.

        Raises:
            InvalidColorError: If the color is not supported.
        """
        return Lines(
            name=name,
            label=label,
            strips=strips,
            style=LineStyle(color=color_from(color), width=width, pattern=pattern),
        )

    @staticmethod
    def dots(
        *, name: str, label: str, positions: Points, color: str, size: float = 4.0
    ) -> Rendering:
        """Returns a rendering of a dot at each position. `size` is the diameter of
        each dot, in screen points. `label` is the text of the legend entry, and
        renderings with the same label appear in one legend entry.

        Raises:
            InvalidColorError: If the color is not supported.
        """
        return Dots(
            name=name,
            label=label,
            positions=positions,
            style=DotStyle(color=color_from(color), size=size),
        )


@dataclass(kw_only=True, frozen=True, eq=False)
class Info:
    """A row of the info table."""

    label: str
    unit: str | None = None


class FrameProvider[F](Protocol):
    def __call__(self) -> AsyncIterator[F]:
        """Returns the frames in step order. The iterator may never end."""
        ...


@dataclass(kw_only=True, frozen=True)
class VisualizationDescription:
    """What to show for a simulation: renderings in the x-y plane, plots over time,
    and an info table.

    Attributes:
        time: The time configuration of the simulation.
        frames: Provides one frame per step.
        background: Renderings shown at every step, below the renderings of the step.
        plots: The plots shown next to the scene.
        info: The rows of the info table.
        region: The region of the x-y plane that is shown.
        retention: Determines which frames are kept.
    """

    time: Time
    frames: "FrameProvider[VisualizationDescription.Frame]"
    background: Sequence[Rendering] = ()
    plots: Plots = ()
    info: Sequence[Info] = ()
    region: Region = field(default_factory=region.fitted)
    retention: FrameRetention = field(default_factory=default_retention)

    @dataclass(kw_only=True, frozen=True)
    class Frame:
        """What a step shows. Every frame must contain renderings with the same names in
        the same order, and a sample for each part of the plots and each info row.

        Attributes:
            renderings: The renderings of the step, rendered above the background.
            lines: The sample of each plot line at the step.
            bands: The lower and upper sample of each plot band at the step.
            bounds: The sample of each plot bound at the step.
            info: The sample of each info row at the step.
        """

        renderings: Sequence[Rendering] = ()
        lines: Mapping[Plot.Line, float] = field(default_factory=dict)
        bands: Mapping[Plot.Band, tuple[float, float]] = field(default_factory=dict)
        bounds: Mapping[Plot.Bound, float] = field(default_factory=dict)
        info: Mapping[Info, float] = field(default_factory=dict)
