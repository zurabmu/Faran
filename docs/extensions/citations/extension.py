import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

from markdown import Extension, Markdown
from markdown.inlinepatterns import InlineProcessor
from markdown.treeprocessors import Treeprocessor
from pybtex.database import BibliographyData, parse_file

from docs.extensions.citations.config import CitationConfig
from docs.extensions.citations.generator import CitationGenerator
from docs.extensions.citations.parser import Citation, CitationParser
from docs.extensions.html import html

CITATION: Final = r"\[@(?P<key>[^\]\s]+)\]"
CONFIG: Final = CitationConfig(
    tag="faran-citation",
    reference_prefix="reference-",
    bibliography_marker="\\bibliography",
)
parse: Final = CitationParser(CONFIG)
generate: Final = CitationGenerator(CONFIG)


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
        return html.create(generate.citation(m["key"])), m.start(0), m.end(0)


class CitationNumbers(Treeprocessor):
    def __init__(self, md: Markdown, bibliography: BibliographyData) -> None:
        super().__init__(md)
        self.bibliography = bibliography

    def run(self, root: Element) -> None:
        citations = parse.citations_in(root)
        numbers = parse.numbers(citations)
        parse.verify_cited_keys(list(numbers), bibliography=self.bibliography)
        markers = parse.bibliography_markers(root, cited=list(numbers))
        number_citations(citations, numbers=numbers)
        replace_with_reference_lists(
            root, markers, numbers=numbers, bibliography=self.bibliography
        )


def number_citations(citations: Sequence[Citation], *, numbers: dict[str, int]) -> None:
    for citation in citations:
        html.set_text(citation.link, generate.label(numbers[citation.key]))


def replace_with_reference_lists(
    root: Element,
    markers: Sequence[Element],
    *,
    numbers: dict[str, int],
    bibliography: BibliographyData,
) -> None:
    for marker in markers:
        references = generate.reference_list(numbers, bibliography=bibliography)
        html.replace(root, marker, new=references)


def makeExtension(*, bib_file: str) -> CitationExtension:
    return CitationExtension(bib_file=bib_file)
