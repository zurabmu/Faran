from typing import AsyncIterator, NamedTuple, Sequence
from dataclasses import replace

from faran_visualizer.visualization.charts import charts_from, samples_of
from faran_visualizer.visualization.description import VisualizationDescription
from faran_visualizer.visualization.frames import numbered
from faran_visualizer.visualization.info import rows_of
from faran_visualizer.visualization.legend import legend_of
from faran_visualizer.visualization.data import VisualizationData, Rendering
from faran_visualizer.visualization.colors import color
from faran_visualizer.theme import Theme


class InconsistentRenderingsError(ValueError):
    """Raised when the frames of a description hold differently named renderings."""


def fixed_data_of(
    description: VisualizationDescription, *, theme: Theme
) -> VisualizationData:
    return VisualizationData(
        time_step_size=description.time_step_size,
        background_color=color(theme.background),
        background=description.background,
        region=description.region,
        charts=charts_from(description.plots, theme=theme),
        legend=legend_of(description.background),
        frames=[],
    )


class ResolvedFrame(NamedTuple):
    data: VisualizationData
    frame: VisualizationData.Frame


async def resolved_frames_of(
    description: VisualizationDescription, *, theme: Theme
) -> AsyncIterator[ResolvedFrame]:
    """Resolves the frames of the description as they are provided, each with the
    visualization data it belongs to. The data holds no frames.

    Raises:
        InconsistentRenderingsError: If a frame holds different renderings than the
            first frame.
    """
    data = fixed_data_of(description, theme=theme)
    first_names: list[str] = []
    async for step, frame in numbered(description.frames()):
        resolved = frame_of(frame, step=step, description=description)
        if step == 0:
            data = with_legend_of(data, first=resolved)
            first_names = names_of(resolved.renderings)
        check_names(resolved, expected=first_names)
        yield ResolvedFrame(data=data, frame=resolved)


def with_legend_of(
    data: VisualizationData, *, first: VisualizationData.Frame
) -> VisualizationData:
    return replace(data, legend=legend_of([*data.background, *first.renderings]))


def frame_of(
    frame: VisualizationDescription.Frame,
    *,
    step: int,
    description: VisualizationDescription,
) -> VisualizationData.Frame:
    return VisualizationData.Frame(
        step=step,
        renderings=frame.renderings,
        info=rows_of(description.info, frame=frame, step=step),
        samples=samples_of(description.plots, frame=frame, step=step),
    )


def check_names(frame: VisualizationData.Frame, *, expected: list[str]) -> None:
    if (found := names_of(frame.renderings)) != expected:
        raise InconsistentRenderingsError(
            f"Step {frame.step} has renderings named {found}, but the first step has "
            f"{expected}. Every step must have the same names in the same order."
        )


def names_of(renderings: Sequence[Rendering]) -> list[str]:
    return [rendering.name for rendering in renderings]
