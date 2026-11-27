from dataclasses import dataclass
from pathlib import Path

from faran_visualizer import (
    CanvasRenderer,
    SimulationVisualizer,
    Theme,
    VisualizationDescription,
    read,
)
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


def visualization_from(renderer: CapturingRenderer) -> Visualization:
    (data,) = renderer.captured
    return Visualization(data=data)


class files:
    @staticmethod
    def in_directory(directory: Path) -> list[str]:
        return sorted(it.name for it in directory.iterdir())

    @staticmethod
    def canvas_json(visualization: Path) -> str:
        """Returns the JSON in a visualization file of the canvas renderer."""
        return read(visualization, renderer=CanvasRenderer()).contents.decode("utf-8")
