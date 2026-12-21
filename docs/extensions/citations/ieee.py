import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from citeproc import (
    Citation,
    CitationItem,
    CitationStylesBibliography,
    CitationStylesStyle,
    formatter,
)
from citeproc.source.json import CiteProcJSON

from docs.extensions.citations.bibtex import CslItem, ReferenceLink
from docs.extensions.html import NewElement, html

STYLE: Final = Path(__file__).with_name("ieee.csl")
NUMBER_LABEL: Final = re.compile(r"^\[\d+\]")


class ieee:
    @staticmethod
    def formatted(items: Mapping[str, CslItem]) -> list[str]:
        return [
            with_commas_inside_quotes(without_label(text))
            for text in ieee_references(items)
        ]

    @staticmethod
    def with_links(text: str, links: Sequence[ReferenceLink]) -> str:
        for link in links:
            text = text.replace(html.escaped(link.text), anchor(link), 1)
        return text


def ieee_references(items: Mapping[str, CslItem]) -> list[str]:
    style = CitationStylesStyle(str(STYLE), validate=False)
    source = CiteProcJSON([dict(item) for item in items.values()])
    references = CitationStylesBibliography(style, source, formatter.html)
    for key in items:
        references.register(Citation([CitationItem(key)]))
    return [str(text) for text in references.bibliography()]


def without_label(text: str) -> str:
    assert NUMBER_LABEL.match(text), (
        f"Expected the IEEE style to start each reference with the [n] label of the reference, but got: {text}"
    )
    return NUMBER_LABEL.sub("", text, count=1).strip()


def with_commas_inside_quotes(text: str) -> str:
    # citeproc-py ignores the locale's punctuation-in-quote rule, which IEEE follows.
    return text.replace("”,", ",”")


def anchor(link: ReferenceLink) -> str:
    return html.rendered(
        NewElement("a", attributes={"href": link.href}, text=link.text)
    )
