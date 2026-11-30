from typing import Sequence
from pathlib import Path
from tempfile import mkdtemp

from faran_visualizer.renderers.canvas.browser import Browser
from faran_visualizer.renderers.canvas.engine import engine
from faran_visualizer.renderers.canvas.page import page_html
from faran_visualizer.visualization import Visualization


def view(visualizations: Sequence[Visualization], *, browser: Browser) -> None:
    """Writes a page for each visualization to a temporary directory and opens it in
    `browser`. The pages stay there after the call returns."""
    directory = Path(mkdtemp(prefix="faran-visualizer-"))
    for visualization in visualizations:
        page = directory / f"{visualization.title}.html"
        _ = page.write_text(
            page_html(visualization, engine=engine.inline(), controls=True),
            encoding="utf-8",
        )
        browser.open(page.as_uri())
