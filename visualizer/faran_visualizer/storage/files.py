from typing import Final, Sequence
from dataclasses import dataclass
from pathlib import Path

from faran_visualizer.visualization import VisualizationData, Renderer, Visualization
from faran_visualizer.storage.header import (
    UnknownVisualizationError,
    with_header,
    without_header,
)

EXTENSION: Final = ".frn"


@dataclass(frozen=True)
class Loaded:
    renderer: Renderer
    visualization: Visualization


def path_in(directory: Path, *, key: str) -> Path:
    """Returns the path of the visualization file saved under `key` in `directory`."""
    return directory / f"{key}{EXTENSION}"


def save(data: VisualizationData, *, renderer: Renderer, to: Path) -> None:
    """Saves the visualization data as a visualization file of `renderer`, titled with the file's
    name without its extension."""
    visualization = renderer.encode(data, title=to.stem)
    _ = to.write_bytes(with_header(visualization.contents, renderer=renderer.name))


def load(path: Path, *, renderers: Sequence[Renderer]) -> Loaded:
    """Reads a visualization file together with the one of `renderers` that saved it.

    Raises:
        UnknownVisualizationError: If the file is not a visualization file, or none
            of `renderers` saved it.
    """
    stored = without_header(path.read_bytes(), path=path)
    return Loaded(
        renderer=renderer_named(stored.renderer, renderers=renderers, path=path),
        visualization=Visualization(title=path.stem, contents=stored.contents),
    )


def renderer_named(name: str, *, renderers: Sequence[Renderer], path: Path) -> Renderer:
    for renderer in renderers:
        if renderer.name == name:
            return renderer
    raise UnknownVisualizationError(
        f"Expected {path} to be saved by one of the renderers "
        f"{', '.join(renderer.name for renderer in renderers)}, "
        f"but it was saved by '{name}'."
    )
