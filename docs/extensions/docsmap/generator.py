from xml.etree.ElementTree import Element

from docs.extensions.html import NewElement


class DocsMapGenerator:
    """Returns descriptions of the HTML of docs map blocks."""

    def block(self) -> NewElement:
        return NewElement("div", attributes={"class": "faran-docs-map"})

    def docs_map(self, destinations: Element) -> NewElement:
        return NewElement("faran-docs-map", children=[destinations])
