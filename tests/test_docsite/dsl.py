from collections.abc import Sequence
from textwrap import dedent
from xml.etree.ElementTree import Element, fromstring, tostring

from markdown import Markdown
from markdown.serializers import to_html_string


class docsite:
    @staticmethod
    def content(markdown: str) -> Element:
        converted = Markdown(
            extensions=["pymdownx.arithmatex"],
            extension_configs={"pymdownx.arithmatex": {"generic": True}},
        ).convert(dedent(markdown).strip())
        return fromstring(f"<div>{converted}</div>")

    @staticmethod
    def algorithm_content(
        lines: str,
        *,
        inputs: str = "- $t$ is the time.",
        outputs: str = "- $x$ is the result.",
    ) -> str:
        return "\n\n".join([dedent(lines).strip(), "Input", inputs, "Output", outputs])

    @staticmethod
    def texts_of(elements: Sequence[Element]) -> list[str]:
        return [
            tostring(element, encoding="unicode", method="text").strip()
            for element in elements
        ]

    @staticmethod
    def rendered(element: Element) -> str:
        return to_html_string(element)
