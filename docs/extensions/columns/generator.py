from xml.etree.ElementTree import Element

from docs.extensions.columns.parser import Columns
from docs.extensions.html import NewElement


class ColumnsGenerator:
    """Returns descriptions of the HTML of columns blocks."""

    def columns(self) -> NewElement:
        return NewElement("div", attributes={"class": "faran-columns"})

    def parts(self, columns: Columns) -> list[NewElement]:
        return [
            column(side="left", contents=columns.left),
            column(side="right", contents=columns.right),
        ]


def column(*, side: str, contents: tuple[Element, ...]) -> NewElement:
    return NewElement(
        "div", attributes={"class": f"faran-columns__{side}"}, children=contents
    )
