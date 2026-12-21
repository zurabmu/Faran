from xml.etree.ElementTree import Element

from docs.extensions.html import NewElement


class GalleryGenerator:
    def gallery(self) -> NewElement:
        return NewElement(
            "faran-gallery", attributes={"data-water-ignores-presses": True}
        )

    def sections(self, sections: list[list[Element]]) -> list[NewElement]:
        return [
            NewElement("section", slot=f"panel-{index}", children=contents)
            for index, contents in enumerate(sections)
        ]
