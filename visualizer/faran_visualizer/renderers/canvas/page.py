from html import escape
from importlib.resources import files
from importlib.resources.abc import Traversable
from string import Template

from faran_visualizer.visualization import Visualization


class EngineMissingError(Exception):
    """Raised when the canvas engine bundle is not in the installed package."""


def page_html(visualization: Visualization) -> str:
    """Returns a standalone HTML page that plays the visualization with the canvas
    engine."""
    return Template(resource("page.html").read_text(encoding="utf-8")).substitute(
        title=escape(visualization.title),
        engine=engine_bundle(),
        animation=script_safe(visualization.contents.decode("utf-8")),
    )


def live_page_html(*, title: str) -> str:
    """Returns an HTML page that shows the frames of the server it comes from as they
    arrive."""
    return Template(resource("live.html").read_text(encoding="utf-8")).substitute(
        title=escape(title), engine=engine_bundle()
    )


def engine_bundle() -> str:
    bundle = resource("engine.js")
    if not bundle.is_file():
        raise EngineMissingError(
            f"The canvas engine bundle {bundle} is missing. "
            "Build it with `just visualizer-engine`."
        )
    return bundle.read_text(encoding="utf-8")


def resource(name: str) -> Traversable:
    return files(__name__) / name


def script_safe(text: str) -> str:
    # NOTE: A "</" inside a script element would end it early.
    return text.replace("</", r"<\/")
