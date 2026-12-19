from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from xml.etree.ElementTree import Element

from pybtex.database import BibliographyData

from docs.extensions.html import html

CITATION: Final = r"\[@(?P<key>[^\]\s]+)\]"
BIBLIOGRAPHY_MARKER: Final = "\\bibliography"
ELEMENT: Final = "faran-citation"
REFERENCE_PREFIX: Final = "reference-"


class CitationError(Exception):
    """Raised when the citations of a page do not match the bibliography."""


@dataclass(frozen=True)
class Citation:
    link: Element
    key: str


class parse:
    """Functions that read citations and `\\bibliography` paragraphs."""

    @staticmethod
    def verify_cited_keys(
        keys: Sequence[str], *, bibliography: BibliographyData
    ) -> None:
        """Raises `CitationError` when `bibliography` does not contain one of `keys`."""
        for key in keys:
            if key not in bibliography.entries:
                raise CitationError(
                    f"Citation key '{key}' is not in the bibliography. "
                    f"Expected one of: {', '.join(sorted(bibliography.entries))}."
                )

    @staticmethod
    def citations_in(root: Element) -> list[Citation]:
        """Returns the citations in `root`, in page order."""
        return [citation_of(element) for element in html.find_all(root, tag=ELEMENT)]

    @staticmethod
    def numbers(citations: Sequence[Citation]) -> dict[str, int]:
        """Numbers the keys in the order in which each key first appears in
        `citations`."""
        keys = dict.fromkeys(citation.key for citation in citations)
        return {key: number for number, key in enumerate(keys, start=1)}

    @staticmethod
    def bibliography_markers(root: Element, *, cited: Sequence[str]) -> list[Element]:
        """Returns the paragraphs of `root` that contain only `\\bibliography`. Raises
        `CitationError` when the page cites keys without such a paragraph, or has such a
        paragraph without citing anything."""
        markers = [
            paragraph
            for paragraph in html.find_all(root, tag="p")
            if html.text_of(paragraph).strip() == BIBLIOGRAPHY_MARKER
        ]
        verify_bibliography_markers(markers, cited=cited)
        return markers


def verify_bibliography_markers(
    markers: Sequence[Element], *, cited: Sequence[str]
) -> None:
    has_marker = len(markers) > 0
    if cited and not has_marker:
        raise CitationError(
            f"Page cites {', '.join(cited)} but has no '{BIBLIOGRAPHY_MARKER}' "
            "paragraph. Expected a paragraph where the reference list goes."
        )
    if has_marker and not cited:
        raise CitationError(
            f"Page has a '{BIBLIOGRAPHY_MARKER}' paragraph but cites nothing. "
            "Expected at least one [@key] citation."
        )


def citation_of(element: Element) -> Citation:
    (link,) = html.children_of(element)
    key = html.attribute(link, "href").removeprefix(f"#{REFERENCE_PREFIX}")
    return Citation(link=link, key=key)
