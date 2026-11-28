from typing import Any
from dataclasses import dataclass, replace
from pathlib import Path
import json

from faran_visualizer import (
    CanvasRenderer,
    MpccVisualizationDescription,
    MpccVisualizer,
    SimulationVisualizer,
    Theme,
    VisualizationDescription,
    read,
)
from tests.dsl.renderers import CapturingRenderer
from tests.dsl.visualization import Visualization

# NOTE: JSON parsed from a file has no static type, so the lines are untyped.
type CanvasLine = dict[str, Any]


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
    def canvas_lines(visualization: Path) -> list[CanvasLine]:
        """Returns the JSON lines of a visualization file of the canvas renderer: the
        parts that stay the same for the whole run, then one line per frame."""
        contents = read(visualization, renderer=CanvasRenderer()).contents
        return [json.loads(line) for line in contents.decode("utf-8").splitlines()]

    @staticmethod
    def canvas_steps(visualization: Path) -> list[int]:
        """Returns the steps of the frames in a visualization file of the canvas
        renderer."""
        return [frame["step"] for frame in files.canvas_lines(visualization)[1:]]
