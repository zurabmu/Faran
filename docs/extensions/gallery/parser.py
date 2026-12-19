from typing import Final
from xml.etree.ElementTree import Element

from docs.extensions.html import html

HEADING_LEVELS: Final = (2, 3, 4)


class GalleryError(Exception):
    """Raised when a gallery block does not start with a heading."""


class parse:
    """Functions that read gallery blocks."""

    @staticmethod
    def sections(children: list[Element]) -> list[list[Element]]:
        """Splits `children` into sections that each start with a heading. Raises
        `GalleryError` when `children` do not start with a heading."""
        verify_first_is_heading(children)
        sections: list[list[Element]] = []
        for child in children:
            if is_heading(child):
                sections.append([])
            sections[-1].append(child)
        return sections


def verify_first_is_heading(children: list[Element]) -> None:
    starts_with_heading = len(children) > 0 and is_heading(children[0])
    if not starts_with_heading:
        raise GalleryError(
            "Expected a gallery block to start with a heading that names the first "
            "section of the gallery, but the block does not."
        )


def is_heading(child: Element) -> bool:
    return html.is_heading(child, levels=HEADING_LEVELS)
