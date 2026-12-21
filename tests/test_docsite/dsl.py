from textwrap import dedent
from xml.etree.ElementTree import Element, fromstring

from markdown import Markdown


class docsite:
    @staticmethod
    def content(markdown: str) -> Element:
        converted = Markdown(
            extensions=["pymdownx.arithmatex"],
            extension_configs={"pymdownx.arithmatex": {"generic": True}},
        ).convert(dedent(markdown).strip())
        return fromstring(f"<div>{converted}</div>")
