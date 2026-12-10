from typing import Annotated
from pathlib import Path

from faran_visualizer.api import read, view
from faran_visualizer.renderers import CanvasRenderer, Engine, RerunRenderer, engine

import typer

app = typer.Typer(
    name="faran-visualizer",
    help="Open and export visualizations of Faran simulations.",
    no_args_is_help=True,
)


@app.callback()
def commands() -> None:
    """Open and export visualizations of Faran simulations."""


@app.command("view")
def view_visualizations(
    visualizations: Annotated[
        list[Path], typer.Argument(help="Paths to visualization files.")
    ],
    browser: Annotated[
        bool,
        typer.Option("--browser", help="Open Rerun visualizations in the browser."),
    ] = False,
) -> None:
    """Open visualizations in a viewer."""
    view(
        visualizations,
        renderers=(RerunRenderer(in_browser=browser), CanvasRenderer()),
    )


@app.command("export")
def export_visualizations(
    visualizations: Annotated[
        list[Path], typer.Argument(help="Paths to canvas visualization files.")
    ],
    output_directory: Annotated[
        Path,
        typer.Option(
            "--output-directory", "-o", help="Directory to save the HTML pages in."
        ),
    ] = Path("."),
    engine_url: Annotated[
        str | None,
        typer.Option(
            "--engine-url",
            help="Load the canvas engine from this URL instead of including it in each page.",
        ),
    ] = None,
    controls: Annotated[
        bool,
        typer.Option(
            "--controls/--no-controls",
            help="Show player controls. Without player controls, a website that shows the page in a frame controls the playback with messages.",
        ),
    ] = True,
) -> None:
    """Export each visualization as an HTML page named after the visualization file."""
    renderer = CanvasRenderer()
    page_engine = engine_from(url=engine_url)
    output_directory.mkdir(parents=True, exist_ok=True)
    for path in visualizations:
        page = renderer.page(
            read(path, renderer=renderer), engine=page_engine, controls=controls
        )
        _ = (output_directory / f"{path.stem}.html").write_text(page, encoding="utf-8")


@app.command("engine")
def save_engine(
    directory: Annotated[
        Path, typer.Argument(help="Directory to save the canvas engine in.")
    ],
) -> None:
    """Save the canvas engine for pages exported with --engine-url."""
    typer.echo(CanvasRenderer.save_engine(directory))


def engine_from(*, url: str | None) -> Engine:
    return engine.inline() if url is None else engine.linked(url=url)


def main() -> None:
    app()
