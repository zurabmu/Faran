from typing import Sequence

from faran_visualizer.inputs import plots_in
from faran_visualizer.visualization.charts import charts_from
from faran_visualizer.visualization.description import VisualizationDescription
from faran_visualizer.visualization.info import rows_at
from faran_visualizer.visualization.legend import legend_of
from faran_visualizer.visualization.data import VisualizationData, Rendering
from faran_visualizer.visualization.colors import color
from faran_visualizer.theme import Theme


class InconsistentRenderingsError(ValueError):
    """Raised when the steps of a description render differently named renderings."""


def data_from(
    description: VisualizationDescription, *, theme: Theme
) -> VisualizationData:
    """Renders every step of the description and resolves its plots and info table, in the
    colors of the theme where the description sets none.

    Raises:
        InconsistentRenderingsError: If a step renders renderings with other names, or in
            another order, than the first step.
    """
    check_step_counts(description)
    frames = [
        frame_at(description, step=step) for step in range(description.step_count)
    ]
    check_names(frames)
    return VisualizationData(
        time_step=description.time_step,
        background_color=color(theme.background),
        background=description.background,
        frames=frames,
        charts=charts_from(
            description.plots, step_count=description.step_count, theme=theme
        ),
        legend=legend_of([*description.background, *first_renderings(frames)]),
    )


def frame_at(
    description: VisualizationDescription, *, step: int
) -> VisualizationData.Frame:
    return VisualizationData.Frame(
        renderings=description.at_step(step), info=rows_at(description.info, step=step)
    )


def first_renderings(frames: Sequence[VisualizationData.Frame]) -> Sequence[Rendering]:
    return frames[0].renderings if frames else []


def check_step_counts(description: VisualizationDescription) -> None:
    for plot in (plot for entry in description.plots for plot in plots_in(entry)):
        for count in plot.step_counts:
            assert count == description.step_count, (
                f"Plot '{plot.name}' has {count} steps, expected {description.step_count}."
            )

    for info in description.info:
        assert len(info.values) == description.step_count, (
            f"Info row '{info.label}' has {len(info.values)} steps, "
            f"expected {description.step_count}."
        )


def check_names(frames: Sequence[VisualizationData.Frame]) -> None:
    expected = names_of(frames[0].renderings) if frames else []
    for step, frame in enumerate(frames):
        if (found := names_of(frame.renderings)) != expected:
            raise InconsistentRenderingsError(
                f"Step {step} renders {found}, but the first step renders {expected}. "
                f"Every step must render the same names in the same order."
            )


def names_of(renderings: Sequence[Rendering]) -> list[str]:
    return [rendering.name for rendering in renderings]
