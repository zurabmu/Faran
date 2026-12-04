import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from tempfile import mkdtemp

import anyio

from faran_visualizer import (
    CanvasRenderer,
    FrameStream,
    SimulationVisualizer,
    connection,
    engine,
    frames,
)

from .config import NAVIGATION_CONFIG
from .navigation import Frame, Navigation
from .theme import transparent_dusk
from .threads import threadless
from .timing import paced


@dataclass
class DocsMap:
    """The navigation of the docs map, visualized while it runs."""

    navigation: Navigation
    stream: FrameStream[Frame] = field(default_factory=lambda: frame_stream())
    aimed: asyncio.Event = field(default_factory=asyncio.Event)

    @staticmethod
    def from_layout(layout_json: str) -> "DocsMap":
        """Creates the docs map for a layout, given as the JSON of a `Layout` in field
        units."""
        return DocsMap(navigation=Navigation.from_layout(layout_json))

    @staticmethod
    def viewer(*, engine_url: str) -> str:
        """Returns the viewer of the visualization that `run` sends, as an HTML page that
        loads the canvas engine from `engine_url`."""
        return CanvasRenderer.live(
            title="Docs map",
            engine=engine.linked(url=engine_url),
            controls=False,
            smoothing=True,
            legend=False,
        )

    async def run(
        self, *, send: Callable[[str], None], planned: Callable[[float], None]
    ) -> None:
        """Visualizes the navigation until cancelled, passing the encoded visualization
        to `send`. After each planner step, `planned` receives how long the step took,
        in milliseconds."""
        visualize = SimulationVisualizer.create(
            output_directory=mkdtemp(prefix="docs-map-"),
            theme=transparent_dusk,
            renderer=CanvasRenderer(connection=connection.forwarding(send=send)),
            view=True,
        )
        with threadless():
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(
                    partial(
                        visualize,
                        self.navigation.description(frames=self.stream),
                        key="docs-map",
                    )
                )
                await self.write_steps(planned=planned)

    def aim(self, place: int) -> None:
        """Starts moving towards the place with the given index, one step at a time."""
        self.navigation.aim(place)
        self.aimed.set()

    def arrive_instantly(self, place: int) -> None:
        """Moves the unicycle to the place with the given index at once."""
        self.stream.write(self.navigation.arrive_instantly(place))

    async def write_steps(self, *, planned: Callable[[float], None]) -> None:
        self.stream.write(self.navigation.frame())
        while True:
            await self.wait_until_changing()
            async with paced(interval=NAVIGATION_CONFIG.step_interval):
                step = self.navigation.advance()
                self.stream.write(step.frame)
                if step.planned:
                    planned(step.planning_milliseconds)

    async def wait_until_changing(self) -> None:
        while not self.navigation.is_changing:
            self.aimed.clear()
            _ = await self.aimed.wait()


def frame_stream() -> FrameStream[Frame]:
    return frames.stream()
