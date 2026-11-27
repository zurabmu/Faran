from typing import Final, Sequence, overload
from itertools import groupby
from pathlib import Path

from faran_visualizer.renderers import CanvasRenderer, RerunRenderer
from faran_visualizer.visualization import Renderer, Visualization
from faran_visualizer.storage import Loaded, load

RENDERERS: Final[tuple[Renderer, ...]] = (RerunRenderer(), CanvasRenderer())


def read(visualization: str | Path, *, renderer: Renderer) -> Visualization:
    """Reads a visualization file that `renderer` saved.

    Raises:
        UnknownVisualizationError: If the file is not a visualization file, or
            `renderer` did not save it.
    """
    return load(Path(visualization), renderers=[renderer]).visualization


def show(visualization: str | Path) -> None:
    """Shows a visualization file in the output of the current Jupyter notebook cell,
    with the renderer that saved it.

    Raises:
        UnknownVisualizationError: If the file is not a visualization file, or no
            renderer saved it.
    """
    loaded = load(Path(visualization), renderers=RENDERERS)
    loaded.renderer.show(loaded.visualization)


@overload
def view(
    visualization: str | Path, /, *, renderers: Sequence[Renderer] = RENDERERS
) -> None: ...


@overload
def view(
    visualizations: Sequence[str | Path],
    /,
    *,
    renderers: Sequence[Renderer] = RENDERERS,
) -> None: ...


def view(
    visualizations: str | Path | Sequence[str | Path],
    /,
    *,
    renderers: Sequence[Renderer] = RENDERERS,
) -> None:
    """Opens one or several visualization files in the viewer of the one of
    `renderers` that saved them, one renderer after another.

    Raises:
        UnknownVisualizationError: If a file is not a visualization file, or none of
            `renderers` saved it.
    """
    loaded = [load(path, renderers=renderers) for path in paths_of(visualizations)]
    for renderer, group in groupby(loaded, key=renderer_of):
        renderer.view([it.visualization for it in group])


def paths_of(visualizations: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(visualizations, str | Path):
        return [Path(visualizations)]
    return [Path(it) for it in visualizations]


def renderer_of(loaded: Loaded) -> Renderer:
    return loaded.renderer
