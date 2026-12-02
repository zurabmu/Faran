import asyncio
from dataclasses import dataclass, field
from functools import partial
from tempfile import mkdtemp

import anyio

from faran_visualizer import (
    FrameStream,
    SimulationVisualizer,
    VisualizationDescription,
    frames,
)

from .config import NAVIGATION_CONFIG
from .forwarding import EncodedSink, ForwardingRenderer
from .navigation import Frame, Navigation
from .theme import dusk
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

    async def run(self, sink: EncodedSink) -> None:
        """Visualizes the navigation until cancelled, passing the encoded visualization
        to `sink`."""
        visualize = SimulationVisualizer.create(
            output_directory=mkdtemp(prefix="docs-map-"),
            theme=dusk,
            renderer=ForwardingRenderer(sink=sink),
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
                await self.write_steps()

    def aim(self, place: int) -> None:
        """Starts moving towards the place with the given index, one step at a time."""
        self.navigation.aim(place)
        self.aimed.set()

    def arrive_instantly(self, place: int) -> None:
        """Moves the unicycle to the place with the given index at once."""
        self.stream.write(self.navigation.arrive_instantly(place))

    async def write_steps(self) -> None:
        self.stream.write(self.navigation.resting_frame())
        while True:
            await self.wait_until_changing()
            async with paced(interval=NAVIGATION_CONFIG.step_interval):
                self.stream.write(self.navigation.advance())

    async def wait_until_changing(self) -> None:
        while not self.navigation.is_changing:
            self.aimed.clear()
            _ = await self.aimed.wait()


def frame_stream() -> FrameStream[Frame]:
    return frames.stream(of=VisualizationDescription.Frame)
