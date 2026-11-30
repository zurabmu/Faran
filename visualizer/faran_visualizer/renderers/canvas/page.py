from html import escape
from json import dumps
from importlib.resources import files
from importlib.resources.abc import Traversable
from string import Template

from faran_visualizer.renderers.canvas.engine import Engine
from faran_visualizer.visualization import Visualization


def page_html(visualization: Visualization, *, engine: Engine, controls: bool) -> str:
    """Returns an HTML page that plays the visualization, with player controls if
    `controls` is true."""
    return Template(resource("page.html").read_text(encoding="utf-8")).substitute(
        title=escape(visualization.title),
        engine=engine.script(),
        visualization=script_safe(visualization.contents.decode("utf-8")),
        controls=dumps(controls),
    )


def live_page_html(*, title: str, engine: Engine) -> str:
    """Returns the HTML page of the live canvas viewer."""
    return Template(resource("live.html").read_text(encoding="utf-8")).substitute(
        title=escape(title), engine=engine.script()
    )


def resource(name: str) -> Traversable:
    return files(__name__) / name


def script_safe(text: str) -> str:
    # NOTE: A "</" inside a script element would end it early.
    return text.replace("</", r"<\/")
