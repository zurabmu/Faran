from typing import Final
from dataclasses import dataclass, field
from pathlib import Path

from faran_visualizer.renderers import CanvasRenderer
from faran_visualizer.visualization import Renderer
from faran_visualizer.theme import Theme

import anyio

type OutputPath = str | Path | anyio.Path
"""A path to save visualizations in."""

DEFAULT_THEME: Final = Theme.default()
DEFAULT_RENDERER: Final = CanvasRenderer()


@dataclass
class VisualizerConfig:
    output_directory: Path = Path.cwd() / "visualizations"
    theme: Theme = field(default_factory=Theme.default)
    renderer: Renderer = DEFAULT_RENDERER
    view: bool = False

    def configure(
        self,
        *,
        output_directory: OutputPath,
        theme: Theme = DEFAULT_THEME,
        renderer: Renderer = DEFAULT_RENDERER,
        view: bool = False,
    ) -> None:
        """Configures every visualizer globally. Every setting is replaced, so a
        setting that is not passed is reset to the default.

        Args:
            output_directory: The directory where visualizations are saved.
            theme: The colors of the visualizations.
            renderer: The renderer that saves the visualizations.
            view: Whether visualizers open the viewer of the renderer.
        """
        self.output_directory = Path(output_directory)
        self.theme = theme
        self.renderer = renderer
        self.view = view


config: Final = VisualizerConfig()
configure: Final = config.configure
