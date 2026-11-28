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
from faran_visualizer.visualization.retention import FrameRetention, default_retention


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
        """Renders polylines through the points of each strip. `width` is in screen
        points. `label` is the text of the legend entry, which renderings with the same
        label share.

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
        """Renders a dot at each position. `size` is the dot diameter in screen points.
        `label` is the text of the legend entry, which renderings with the same label
        share.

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
    """A row of the info table. Each frame gives its number at that step."""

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
        time_step_size: The time between two steps, in seconds.
        frames: Provides one frame per step. The visualizer calls it once.
        background: Renderings shown at every step, below the renderings of the step.
        plots: The plots shown next to the scene.
        info: The rows of the info table.
        retention: Decides which frames the saved visualization keeps.
    """

    time_step_size: float
    frames: "FrameProvider[VisualizationDescription.Frame]"
    background: Sequence[Rendering] = ()
    plots: Plots = ()
    info: Sequence[Info] = ()
    retention: FrameRetention = field(default_factory=default_retention)

    @dataclass(kw_only=True, frozen=True)
    class Frame:
        """What a step shows. Every frame must render the same rendering names in the
        same order, and give a number for every line, band and bound of the plots and
        for every info row.

        Attributes:
            renderings: The renderings of the step, rendered above the background.
            lines: The number of each plot line at this step.
            bands: The lower and upper number of each plot band at this step.
            bounds: The number of each plot bound at this step.
            info: The number of each info row at this step.
        """

        renderings: Sequence[Rendering] = ()
        lines: Mapping[Plot.Line, float] = field(default_factory=dict)
        bands: Mapping[Plot.Band, tuple[float, float]] = field(default_factory=dict)
        bounds: Mapping[Plot.Bound, float] = field(default_factory=dict)
        info: Mapping[Info, float] = field(default_factory=dict)
