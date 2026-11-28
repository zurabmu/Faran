from typing import AsyncIterator, Sequence
from dataclasses import replace

from faran_visualizer.visualization.charts import charts_from, samples_of
from faran_visualizer.visualization.description import VisualizationDescription
from faran_visualizer.visualization.info import rows_of
from faran_visualizer.visualization.legend import legend_of
from faran_visualizer.visualization.data import VisualizationData, Rendering
from faran_visualizer.visualization.colors import color
from faran_visualizer.theme import Theme


class InconsistentRenderingsError(ValueError):
    """Raised when the frames of a description render differently named renderings."""


def fixed_data_of(
    description: VisualizationDescription, *, theme: Theme
) -> VisualizationData:
    """Returns the parts of the visualization data that stay the same for the whole run,
    in the colors of the theme where the description sets none, without frames."""
    return VisualizationData(
        time_step_size=description.time_step_size,
        background_color=color(theme.background),
        background=description.background,
        charts=charts_from(description.plots, theme=theme),
        legend=legend_of(description.background),
        frames=[],
    )


def with_legend_of(
    data: VisualizationData, *, first: VisualizationData.Frame
) -> VisualizationData:
    """Returns the data with the legend of its background and the first frame."""
    return replace(data, legend=legend_of([*data.background, *first.renderings]))


async def frames_from(
    description: VisualizationDescription,
) -> AsyncIterator[VisualizationData.Frame]:
    """Resolves the frames of the description one at a time, as its frame provider
    gives them.

    Raises:
        InconsistentRenderingsError: If a frame renders renderings with other names, or
            in another order, than the first frame.
    """
    step = 0
    first_names: list[str] = []
    async for frame in description.frames():
        resolved = frame_of(frame, step=step, description=description)
        if step == 0:
            first_names = names_of(resolved.renderings)
        check_names(resolved, expected=first_names)
        yield resolved
        step += 1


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
            f"Step {frame.step} renders {found}, but the first step renders {expected}. "
            f"Every step must render the same names in the same order."
        )


def names_of(renderings: Sequence[Rendering]) -> list[str]:
    return [rendering.name for rendering in renderings]
