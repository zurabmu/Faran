from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Final

from faran_visualizer import (
    CanvasRenderer,
    FrameRetention,
    MpccVisualizationDescription,
    MpccVisualizer,
    Renderer,
    SimulationVisualizer,
    Theme,
    VisualizationDescription,
    frames,
    read,
    visualizer,
)
from tests.dsl.canvas import canvas
from tests.dsl.frames import robot
from tests.dsl.renderers import CapturingRenderer
from tests.dsl.visualization import Visualization

import anyio

STREAM_TIMEOUT: Final = 5.0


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


@dataclass(frozen=True)
class Streaming:
    """Writes frames one at a time to a frame stream that a visualizer saves while
    the frames are written."""

    directory: Path

    async def saved_steps(
        self,
        written: Sequence[VisualizationDescription.Frame],
        *,
        retention: FrameRetention,
    ) -> list[int]:
        """Returns the steps in the saved file once the stream is closed."""
        await self.write(written, retention=retention, after_each_write=lambda: None)
        return files.canvas_steps(self.saved_file)

    async def saved_steps_while_writing(
        self,
        written: Sequence[VisualizationDescription.Frame],
        *,
        retention: FrameRetention,
    ) -> list[list[int]]:
        """Returns the steps in the saved file after each written frame."""
        saved: list[list[int]] = []
        await self.write(
            written,
            retention=retention,
            after_each_write=lambda: saved.append(files.canvas_steps(self.saved_file)),
        )
        return saved

    async def write(
        self,
        written: Sequence[VisualizationDescription.Frame],
        *,
        retention: FrameRetention,
        after_each_write: Callable[[], None],
    ) -> None:
        visualize = visualizer.simulation(
            output_directory=self.directory, output="results"
        )
        description = partial(
            VisualizationDescription, time_step_size=0.1, retention=retention
        )
        with anyio.fail_after(STREAM_TIMEOUT):
            async with anyio.create_task_group() as tasks:
                with frames.stream() as stream:
                    tasks.start_soon(
                        partial(visualize, description(frames=stream), key="run")
                    )
                    for frame in written:
                        stream.write(frame)
                        await anyio.wait_all_tasks_blocked()
                        after_each_write()

    @property
    def saved_file(self) -> Path:
        return self.directory / "results" / "run.frn"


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
    async def saved(directory: Path, *, key: str, renderer: Renderer) -> Path:
        """Saves a short visualization with `renderer` and returns the path of the
        file."""
        await visualizer.simulation(
            output="results", output_directory=directory, renderer=renderer
        )(
            VisualizationDescription(
                time_step_size=0.1, frames=frames.of([robot.at(0.0), robot.at(1.0)])
            ),
            key=key,
        )
        return directory / "results" / f"{key}.frn"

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
