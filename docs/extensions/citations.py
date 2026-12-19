import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

from markdown import Extension, Markdown
from markdown.inlinepatterns import InlineProcessor
from markdown.treeprocessors import Treeprocessor
from pybtex.database import BibliographyData, parse_file

from docs.extensions.html import NewElement, html
from docs.extensions.references import formatted_references

CITATION: Final = r"\[@(?P<key>[^\]\s]+)\]"
BIBLIOGRAPHY_MARKER: Final = "\\bibliography"
REFERENCE_PREFIX: Final = "reference-"


class CitationError(Exception):
    """Raised when the citations of a page do not match the bibliography."""


class CitationExtension(Extension):
    """Replaces `[@key]` with a numbered link, and each paragraph that contains only
    `\\bibliography` with a reference list.

    The references are numbered in the order in which a page first cites each key.
    `CitationError` is raised when a page cites a key that the BibTeX file does not
    contain, cites without a `\\bibliography` paragraph, or has the paragraph without
    citing anything.
    """

    def __init__(self, *, bib_file: str) -> None:
        self.bib_file = bib_file
        super().__init__()

    def extendMarkdown(self, md: Markdown) -> None:
        bibliography = parse_file(Path(self.bib_file), bib_format="bibtex")
        md.inlinePatterns.register(CitationProcessor(CITATION, md), "citations", 175)
        md.treeprocessors.register(
            CitationNumbers(md, bibliography), "citation_numbers", 19
        )


class CitationProcessor(InlineProcessor):
    def handleMatch(self, m: re.Match[str], data: str) -> tuple[Element, int, int]:
        return html.create(element.citation(m["key"])), m.start(0), m.end(0)


class CitationNumbers(Treeprocessor):
    def __init__(self, md: Markdown, bibliography: BibliographyData) -> None:
        super().__init__(md)
        self.bibliography = bibliography

    def run(self, root: Element) -> None:
        citations = element.citations_in(root)
        keys = cited_keys(citations)
        self.verify_known(keys)
        markers = element.bibliography_markers_in(root)
        verify_bibliography_marker(markers, keys)
        numbers = {key: number for number, key in enumerate(keys, start=1)}
        number_citations(citations, numbers=numbers)
        for marker in markers:
            html.replace(root, marker, new=self.reference_list(numbers))

    def verify_known(self, keys: Sequence[str]) -> None:
        for key in keys:
            if key not in self.bibliography.entries:
                raise CitationError(
                    f"Citation key '{key}' is not in the bibliography. "
                    f"Expected one of: {', '.join(sorted(self.bibliography.entries))}."
                )

    def reference_list(self, numbers: dict[str, int]) -> NewElement:
        texts = formatted_references(self.bibliography, list(numbers))
        return element.reference_list(numbers, texts=texts)


def cited_keys(citations: Sequence[Element]) -> list[str]:
    return list(dict.fromkeys(element.key_of(citation) for citation in citations))


def verify_bibliography_marker(markers: Sequence[Element], keys: Sequence[str]) -> None:
    has_marker = len(markers) > 0
    if keys and not has_marker:
        raise CitationError(
            f"Page cites {', '.join(keys)} but has no '{BIBLIOGRAPHY_MARKER}' "
            "paragraph. Expected a paragraph where the reference list goes."
        )
    if has_marker and not keys:
        raise CitationError(
            f"Page has a '{BIBLIOGRAPHY_MARKER}' paragraph but cites nothing. "
            "Expected at least one [@key] citation."
        )


def number_citations(citations: Sequence[Element], *, numbers: dict[str, int]) -> None:
    for citation in citations:
        label = element.label(numbers[element.key_of(citation)])
        html.set_text(element.link_of(citation), label)


def reference_id(key: str) -> str:
    return f"{REFERENCE_PREFIX}{key}"


class element:
    @staticmethod
    def citation(key: str) -> NewElement:
        link = NewElement(
            "a", attributes={"class": "faran-citation", "href": f"#{reference_id(key)}"}
        )
        return NewElement("faran-citation", children=[link])

    @staticmethod
    def citations_in(root: Element) -> list[Element]:
        return html.find_all(root, tag="faran-citation")

    @staticmethod
    def link_of(citation: Element) -> Element:
        (link,) = html.children_of(citation)
        return link

    @staticmethod
    def key_of(citation: Element) -> str:
        href = html.attribute(element.link_of(citation), "href")
        return href.removeprefix(f"#{REFERENCE_PREFIX}")

    @staticmethod
    def label(number: int) -> str:
        return f"[{number}]"

    @staticmethod
    def bibliography_markers_in(root: Element) -> list[Element]:
        return [
            paragraph
            for paragraph in html.find_all(root, tag="p")
            if html.text_of(paragraph).strip() == BIBLIOGRAPHY_MARKER
        ]

    @staticmethod
    def reference_list(numbers: dict[str, int], *, texts: list[str]) -> NewElement:
        return NewElement(
            "ol",
            attributes={"class": "faran-references"},
            children=[
                element.reference(key, number=numbers[key], text=text)
                for key, text in zip(numbers, texts, strict=True)
            ],
        )

    @staticmethod
    def reference(key: str, *, number: int, text: str) -> NewElement:
        label = NewElement(
            "span",
            attributes={"class": "faran-reference__label"},
            text=element.label(number),
        )
        reference_text = NewElement(
            "span", attributes={"class": "faran-reference__text"}, inner_html=text
        )
        return NewElement(
            "li", attributes={"id": reference_id(key)}, children=[label, reference_text]
        )


def makeExtension(*, bib_file: str) -> CitationExtension:
    return CitationExtension(bib_file=bib_file)
