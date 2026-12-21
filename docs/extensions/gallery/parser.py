from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html


class GalleryError(Exception):
    pass


@dataclass(frozen=True)
class GalleryParser:
    heading_levels: tuple[int, ...]

    def sections(self, children: list[Element]) -> list[list[Element]]:
        self._verify_first_is_heading(children)
        sections: list[list[Element]] = []
        for child in children:
            if self._is_heading(child):
                sections.append([])
            sections[-1].append(child)
        return sections

    def _verify_first_is_heading(self, children: list[Element]) -> None:
        starts_with_heading = len(children) > 0 and self._is_heading(children[0])
        if not starts_with_heading:
            raise GalleryError(
                "Expected a gallery block to start with a heading that names the first "
                "section of the gallery, but the block does not."
            )

    def _is_heading(self, child: Element) -> bool:
        return html.is_heading(child, levels=self.heading_levels)
