from pathlib import Path

from faran_visualizer import CanvasRenderer, RerunRenderer, UnknownVisualizationError
from faran_visualizer.cli import app
from tests.dsl import files

from typer.testing import CliRunner


async def test_that_a_page_is_exported_for_each_visualization(tmp_path: Path) -> None:
    first = await files.saved(tmp_path, key="first", renderer=CanvasRenderer())
    second = await files.saved(tmp_path, key="second", renderer=CanvasRenderer())

    result = CliRunner().invoke(
        app, ["export", str(first), str(second), "-o", str(tmp_path / "site")]
    )

    assert result.exit_code == 0, result.output
    assert files.in_directory(tmp_path / "site") == ["first.html", "second.html"]


async def test_that_exported_pages_load_the_engine_from_the_given_url(
    tmp_path: Path,
) -> None:
    saved = await files.saved(tmp_path, key="run", renderer=CanvasRenderer())

    result = CliRunner().invoke(
        app,
        [
            "export",
            str(saved),
            "-o",
            str(tmp_path / "site"),
            "--engine-url",
            "/assets/engine.js",
        ],
    )

    assert result.exit_code == 0, result.output
    page = (tmp_path / "site" / "run.html").read_text(encoding="utf-8")
    assert 'src="/assets/engine.js"' in page


async def test_that_a_rerun_visualization_is_not_exported(tmp_path: Path) -> None:
    saved = await files.saved(tmp_path, key="run", renderer=RerunRenderer())

    result = CliRunner().invoke(
        app, ["export", str(saved), "-o", str(tmp_path / "site")]
    )

    assert isinstance(result.exception, UnknownVisualizationError)


def test_that_the_engine_is_written_to_the_given_directory(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["engine", str(tmp_path / "assets")])

    assert result.exit_code == 0, result.output
    assert files.in_directory(tmp_path / "assets") == ["engine.js"]
