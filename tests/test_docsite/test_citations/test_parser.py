from xml.etree.ElementTree import Element

from docs.extensions.citations import Citation, CitationError, generate, parse

from pybtex.database import BibliographyData, Entry
from pytest import fixture, raises
from tests.test_docsite.dsl import docsite


@fixture
def bibliography() -> BibliographyData:
    return BibliographyData(entries={"Thrun2005": Entry("book")})


def test_that_a_key_in_the_bibliography_can_be_cited(
    bibliography: BibliographyData,
) -> None:
    parse.verify_cited_keys(["Thrun2005"], bibliography=bibliography)


def test_that_a_paragraph_is_a_marker_only_when_it_contains_nothing_but_the_marker() -> (
    None
):
    page = docsite.content("See \\bibliography for details.\n\n\\bibliography")

    markers = parse.bibliography_markers(page, cited=["Thrun2005"])

    assert docsite.texts_of(markers) == ["\\bibliography"]


def test_that_parsing_fails_when_a_page_has_a_bibliography_marker_but_cites_nothing() -> (
    None
):
    with raises(CitationError, match="cites nothing"):
        parse.bibliography_markers(docsite.content("\\bibliography"), cited=[])


def test_that_the_citations_of_a_page_are_found_in_page_order() -> None:
    page = Element("div")
    page.extend(generate.citation(key).build() for key in ["Camacho2004", "Thrun2005"])

    assert [citation.key for citation in parse.citations_in(page)] == [
        "Camacho2004",
        "Thrun2005",
    ]


def test_that_references_are_numbered_in_order_of_first_citation() -> None:
    citations = [
        Citation(link=Element("a"), key="Camacho2004"),
        Citation(link=Element("a"), key="Thrun2005"),
        Citation(link=Element("a"), key="Camacho2004"),
    ]

    assert parse.numbers(citations) == {"Camacho2004": 1, "Thrun2005": 2}
