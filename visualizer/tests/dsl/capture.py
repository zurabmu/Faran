from dataclasses import dataclass, replace
from pathlib import Path

from faran_visualizer import (
    CanvasRenderer,
    MpccVisualizationDescription,
    MpccVisualizer,
    SimulationVisualizer,
    Theme,
    VisualizationDescription,
    read,
)
from tests.dsl.canvas import canvas
from tests.dsl.renderers import CapturingRenderer
from tests.dsl.visualization import Visualization


@dataclass(frozen=True)
class Visualize:
    """Runs a visualizer and returns what it hands to its renderer."""

    directory: Path

    async def description(
        self, description: VisualizationDescription, *, theme: Theme = Theme.default()
    ) -> Visualization:
        renderer = CapturingRenderer()
        await SimulationVisualizer(
            output=self.directory, renderer=renderer, theme=theme
        )(description, key="description")
        return visualization_from(renderer)

    async def mpcc(self, description: MpccVisualizationDescription) -> Visualization:
        renderer = CapturingRenderer()
        await MpccVisualizer.create(output_directory=self.directory, renderer=renderer)(
            description, key="description"
        )
        return visualization_from(renderer)


def visualization_from(renderer: CapturingRenderer) -> Visualization:
    frames = {
        frame.step: frame
        for frame in [
            *(frame for data in renderer.encoded for frame in data.frames),
            *renderer.appended,
        ]
    }
    return Visualization(
        data=replace(
            renderer.encoded[-1], frames=[frames[step] for step in sorted(frames)]
        )
    )


class files:
    @staticmethod
    def in_directory(directory: Path) -> list[str]:
        return sorted(it.name for it in directory.iterdir())

    @staticmethod
    def canvas_visualization(visualization: Path) -> Visualization:
        """Returns the visualization in a visualization file of the canvas renderer."""
        contents = read(visualization, renderer=CanvasRenderer()).contents
        return Visualization(data=canvas.visualization(contents.decode("utf-8")))

    @staticmethod
    def canvas_steps(visualization: Path) -> list[int]:
        """Returns the steps of the frames in a visualization file of the canvas
        renderer."""
        contents = read(visualization, renderer=CanvasRenderer()).contents
        return CanvasRenderer.steps(contents.decode("utf-8"))
