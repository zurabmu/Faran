from xml.etree.ElementTree import Element

from docs.extensions.columns.reader import Columns
from docs.extensions.html import NewElement


class ColumnsGenerator:
    def columns(self) -> NewElement:
        return NewElement("div", attributes={"class": "faran-columns"})

    def children(self, columns: Columns) -> list[NewElement]:
        return [
            column(side="left", contents=columns.left),
            column(side="right", contents=columns.right),
        ]


def column(*, side: str, contents: tuple[Element, ...]) -> NewElement:
    return NewElement(
        "div", attributes={"class": f"faran-columns__{side}"}, children=contents
    )
