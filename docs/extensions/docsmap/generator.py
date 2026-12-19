from xml.etree.ElementTree import Element

from docs.extensions.html import NewElement


class generate:
    """Functions that return descriptions of the HTML of docs map blocks."""

    @staticmethod
    def block() -> NewElement:
        return NewElement("div", attributes={"class": "faran-docs-map"})

    @staticmethod
    def docs_map(destinations: Element) -> NewElement:
        return NewElement("faran-docs-map", children=[destinations])
