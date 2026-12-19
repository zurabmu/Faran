from xml.etree.ElementTree import Element

from docs.extensions.html import NewElement


class generate:
    """Functions that return descriptions of the HTML of gallery blocks."""

    @staticmethod
    def gallery() -> NewElement:
        return NewElement(
            "faran-gallery", attributes={"data-water-ignores-presses": True}
        )

    @staticmethod
    def sections(sections: list[list[Element]]) -> list[NewElement]:
        return [
            NewElement("section", slot=f"panel-{index}", children=contents)
            for index, contents in enumerate(sections)
        ]
