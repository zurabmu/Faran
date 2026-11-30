from typing import Final
from html import escape

from faran_visualizer.renderers.canvas.engine import engine
from faran_visualizer.renderers.canvas.page import page_html
from faran_visualizer.visualization import Visualization

NOTEBOOK_VIEWER_HEIGHT: Final = 600


def show(visualization: Visualization) -> None:
    """Shows the visualization in the output of the current Jupyter notebook cell."""
    from IPython.display import HTML, display

    display(
        HTML(
            f'<iframe srcdoc="{escape(page_html(visualization, engine=engine.inline(), controls=True))}" '
            f'style="width:100%;border:0" height="{NOTEBOOK_VIEWER_HEIGHT}"></iframe>'
        )
    )
