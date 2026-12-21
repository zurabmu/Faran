from collections.abc import Sequence
from textwrap import dedent
from xml.etree.ElementTree import Element, fromstring, tostring

from markdown import Markdown


class docsite:
    @staticmethod
    def content(markdown: str) -> Element:
        converted = Markdown(
            extensions=["pymdownx.arithmatex"],
            extension_configs={"pymdownx.arithmatex": {"generic": True}},
        ).convert(dedent(markdown).strip())
        return fromstring(f"<div>{converted}</div>")

    @staticmethod
    def texts_of(elements: Sequence[Element]) -> list[str]:
        return [
            tostring(element, encoding="unicode", method="text").strip()
            for element in elements
        ]
