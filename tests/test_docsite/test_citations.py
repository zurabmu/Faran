from xml.etree.ElementTree import Element

from docs.extensions.citations import (
    Citation,
    CitationConfig,
    CitationError,
    CitationParser,
)

from pybtex.database import BibliographyData, Entry
from pytest import fixture, raises
from tests.test_docsite.dsl import docsite


@fixture
def parse() -> CitationParser:
    return CitationParser(
        CitationConfig(
            tag="test-citation",
            reference_prefix="reference-",
            bibliography_marker="\\bibliography",
        )
    )


def test_that_references_are_numbered_in_order_of_first_citation(
    parse: CitationParser,
) -> None:
    citations = [
        Citation(link=Element("a"), key="Camacho2004"),
        Citation(link=Element("a"), key="Thrun2005"),
        Citation(link=Element("a"), key="Camacho2004"),
    ]

    assert parse.numbers(citations) == {"Camacho2004": 1, "Thrun2005": 2}


def test_that_parsing_fails_when_a_cited_key_is_not_in_the_bibliography(
    parse: CitationParser,
) -> None:
    bibliography = BibliographyData(entries={"Thrun2005": Entry("book")})

    with raises(CitationError, match="'Missing2020' is not in the bibliography"):
        parse.verify_cited_keys(["Missing2020"], bibliography=bibliography)


def test_that_a_paragraph_is_a_marker_only_when_it_contains_nothing_but_the_marker(
    parse: CitationParser,
) -> None:
    page = docsite.content("See \\bibliography for details.\n\n\\bibliography")

    markers = parse.bibliography_markers(page, cited=["Thrun2005"])

    assert docsite.texts_of(markers) == ["\\bibliography"]


def test_that_parsing_fails_when_a_page_cites_without_a_bibliography_marker(
    parse: CitationParser,
) -> None:
    with raises(CitationError, match="no '\\\\bibliography' paragraph"):
        parse.bibliography_markers(docsite.content("Cited."), cited=["Thrun2005"])


def test_that_parsing_fails_when_a_page_has_a_bibliography_marker_but_cites_nothing(
    parse: CitationParser,
) -> None:
    with raises(CitationError, match="cites nothing"):
        parse.bibliography_markers(docsite.content("\\bibliography"), cited=[])
