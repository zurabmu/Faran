from collections.abc import Sequence
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from pybtex.database import BibliographyData

from docs.extensions.citations.config import CitationConfig
from docs.extensions.html import html


class CitationError(Exception):
    """Raised when the citations of a page do not match the bibliography."""


@dataclass(frozen=True)
class Citation:
    link: Element
    key: str


@dataclass(frozen=True)
class CitationParser:
    """Reads citations and the paragraphs that mark the place of the reference list."""

    config: CitationConfig

    def verify_cited_keys(
        self, keys: Sequence[str], *, bibliography: BibliographyData
    ) -> None:
        """Raises `CitationError` when `bibliography` does not contain one of `keys`."""
        for key in keys:
            if key not in bibliography.entries:
                raise CitationError(
                    f"Citation key '{key}' is not in the bibliography. "
                    f"Expected one of: {', '.join(sorted(bibliography.entries))}."
                )

    def citations_in(self, root: Element) -> list[Citation]:
        """Returns the citations in `root`, in page order."""
        return [
            self._citation_of(element)
            for element in html.find_all(root, tag=self.config.tag)
        ]

    def numbers(self, citations: Sequence[Citation]) -> dict[str, int]:
        """Numbers the keys in the order in which each key first appears in
        `citations`."""
        keys = dict.fromkeys(citation.key for citation in citations)
        return {key: number for number, key in enumerate(keys, start=1)}

    def bibliography_markers(
        self, root: Element, *, cited: Sequence[str]
    ) -> list[Element]:
        """Returns the paragraphs of `root` that contain only the bibliography marker.
        Raises `CitationError` when the page cites keys without such a paragraph, or has
        such a paragraph without citing anything."""
        markers = [
            paragraph
            for paragraph in html.find_all(root, tag="p")
            if html.text_of(paragraph).strip() == self.config.bibliography_marker
        ]
        self._verify_bibliography_markers(markers, cited=cited)
        return markers

    def _verify_bibliography_markers(
        self, markers: Sequence[Element], *, cited: Sequence[str]
    ) -> None:
        marker = self.config.bibliography_marker
        has_marker = len(markers) > 0
        if cited and not has_marker:
            raise CitationError(
                f"Page cites {', '.join(cited)} but has no '{marker}' paragraph. "
                "Expected a paragraph where the reference list goes."
            )
        if has_marker and not cited:
            raise CitationError(
                f"Page has a '{marker}' paragraph but cites nothing. "
                "Expected at least one [@key] citation."
            )

    def _citation_of(self, element: Element) -> Citation:
        (link,) = html.children_of(element)
        href = html.attribute(link, "href")
        key = href.removeprefix(f"#{self.config.reference_prefix}")
        return Citation(link=link, key=key)
