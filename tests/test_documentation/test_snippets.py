from pathlib import Path

from docs.lab import SnippetVisualizationError, run_snippet
from faran_visualizer import CanvasRenderer

from pytest import mark, raises


def snippets() -> list[Path]:
    return sorted(Path("docs/snippets").glob("*.py"))


@mark.docs
@mark.asyncio
@mark.parametrize("snippet", snippets(), ids=lambda path: path.stem)
async def test_that_documentation_snippet_saves_a_visualization_with_frames(
    snippet: Path,
) -> None:
    visualization = await run_snippet(snippet.read_text(encoding="utf-8"))

    assert len(CanvasRenderer.steps(visualization.contents.decode("utf-8"))) > 0


@mark.asyncio
async def test_that_snippet_runner_rejects_snippet_without_visualization() -> None:
    with raises(SnippetVisualizationError, match="saved 0"):
        await run_snippet("x = 1")
