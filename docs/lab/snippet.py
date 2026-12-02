import asyncio
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from faran_visualizer import CanvasRenderer, Visualization, configure, engine, read

from .theme import dusk
from .threads import replaced, threadless

type Scheduled = list[asyncio.Future[Any]]


class SnippetVisualizationError(Exception):
    """Raised when a documentation snippet does not save exactly one visualization."""


async def export_snippet(source: str, *, engine_url: str) -> str:
    """Runs a documentation snippet like `run_snippet`, and returns the visualization that
    the snippet saved as an HTML page without player controls. The page loads the canvas
    engine from `engine_url`.

    Raises:
        SnippetVisualizationError: If the snippet saved no visualization or more than one.
    """
    return CanvasRenderer().page(
        await run_snippet(source), engine=engine.linked(url=engine_url), controls=False
    )


async def run_snippet(source: str) -> Visualization:
    """Runs a documentation snippet as `__main__` and returns the one visualization that
    the snippet saved with the canvas renderer. Leaves the visualizer configured for the
    canvas renderer.

    Raises:
        SnippetVisualizationError: If the snippet saved no visualization or more than one.
    """
    with TemporaryDirectory() as directory:
        output = Path(directory)
        save_canvas_visualizations_in(output)
        await run_as_main(source)
        return visualization_in(output)


def save_canvas_visualizations_in(output: Path) -> None:
    configure(output_directory=output, theme=dusk, renderer=CanvasRenderer())


async def run_as_main(source: str) -> None:
    with running_loop_only() as scheduled:
        exec(compile(source, "snippet.py", "exec"), {"__name__": "__main__"})
        await asyncio.gather(*scheduled)


@contextmanager
def running_loop_only() -> Iterator[Scheduled]:
    # Pyodide cannot start a second event loop, so the snippet's coroutines run on the
    # running loop instead.
    scheduled: Scheduled = []
    with replaced(asyncio, "run", scheduling_into(scheduled)), threadless():
        yield scheduled


def scheduling_into(scheduled: Scheduled) -> Callable[..., None]:
    def schedule(main: Coroutine[Any, Any, Any], **_: object) -> None:
        scheduled.append(asyncio.ensure_future(main))

    return schedule


def visualization_in(output: Path) -> Visualization:
    saved = sorted(output.rglob("*.frn"))
    if len(saved) != 1:
        raise SnippetVisualizationError(
            f"Expected the snippet to save one visualization, but it saved {len(saved)}: "
            f"{[path.name for path in saved]}."
        )
    return read(saved[0], renderer=CanvasRenderer())
