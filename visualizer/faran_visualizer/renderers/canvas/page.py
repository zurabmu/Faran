from html import escape
from json import dumps
from importlib.resources import files
from importlib.resources.abc import Traversable
from string import Template

from faran_visualizer.renderers.canvas.engine import Engine
from faran_visualizer.visualization import Visualization


def page_html(visualization: Visualization, *, engine: Engine, controls: bool) -> str:
    return Template(resource("page.html").read_text(encoding="utf-8")).substitute(
        title=escape(visualization.title),
        engine=engine.script(),
        visualization=script_safe(visualization.contents.decode("utf-8")),
        controls=dumps(controls),
    )


def live_html(
    *,
    title: str,
    engine: Engine,
    parts: str,
    controls: bool,
    smoothing: bool,
    legend: bool,
) -> str:
    return Template(resource("live.html").read_text(encoding="utf-8")).substitute(
        title=escape(title),
        engine=engine.script(),
        parts=parts,
        options=dumps({"controls": controls, "smoothing": smoothing, "legend": legend}),
    )


def served_parts() -> str:
    return "FaranCanvas.live.served()"


def forwarded_parts() -> str:
    return "FaranCanvas.live.forwarded()"


def resource(name: str) -> Traversable:
    return files(__name__) / name


def script_safe(text: str) -> str:
    # NOTE: A "</" inside a script element can end the script element early.
    return text.replace("</", r"<\/")
