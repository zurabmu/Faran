from dataclasses import dataclass
from pathlib import Path

from faran_visualizer.api.config import OutputPath, config
from faran_visualizer.visualization import (
    Renderer,
    RetainingSink,
    VisualizationDescription,
    retention,
    stream,
)
from faran_visualizer.storage import FileSink, path_in
from faran_visualizer.theme import Theme

import anyio


@dataclass(kw_only=True, frozen=True)
class SimulationVisualizer:
    output: Path
    renderer: Renderer
    theme: Theme
    view: bool = False

    @staticmethod
    def create(
        *,
        output: str = "simulation",
        output_directory: OutputPath | None = None,
        theme: Theme | None = None,
        renderer: Renderer | None = None,
        view: bool | None = None,
    ) -> "SimulationVisualizer":
        """Creates a visualizer that saves visualizations in
        `<output_directory>/<output>`, and opens the renderer's viewer if `view` is
        true. Omitted configuration values are taken from the global configuration."""
        directory = (
            Path(output_directory)
            if output_directory is not None
            else config.output_directory
        )
        return SimulationVisualizer(
            output=directory / output,
            renderer=renderer if renderer is not None else config.renderer,
            theme=theme if theme is not None else config.theme,
            view=view if view is not None else config.view,
        )

    async def __call__(
        self, description: VisualizationDescription, *, key: str
    ) -> None:
        """Saves the frames that the description's retention keeps as the visualization
        file `<output>/<key>.frn`, writing each frame as it arrives. The viewer, if
        opened, shows every frame.

        Raises:
            InconsistentRenderingsError: If the frames of the visualization description
                render differently named renderings.
        """
        path = path_in(self.output, key=key)
        await anyio.Path(self.output).mkdir(parents=True, exist_ok=True)
        await stream(
            description,
            theme=self.theme,
            sinks=[
                RetainingSink(
                    retention=description.retention,
                    sink=FileSink(path, renderer=self.renderer),
                ),
                *self._viewer_sinks(key=key),
            ],
        )
        print(f"Saved: {path}")

    async def can_visualize(self, data: object) -> bool:
        return isinstance(data, VisualizationDescription)

    def _viewer_sinks(self, *, key: str) -> list[RetainingSink]:
        if not self.view:
            return []

        return [
            RetainingSink(
                retention=retention.last(steps=1),
                sink=self.renderer.viewer(title=key),
            )
        ]
