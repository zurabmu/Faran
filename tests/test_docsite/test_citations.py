from textwrap import dedent
from xml.etree.ElementTree import Element

from docs.extensions import (
    Citation,
    CitationConfig,
    CitationError,
    CitationReader,
    ReferenceLink,
)

from pybtex.database import BibliographyData, parse_string
from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def read() -> CitationReader:
    return CitationReader(
        CitationConfig(
            tag="test-citation",
            reference_prefix="reference-",
            bibliography_marker="\\bibliography",
        )
    )


@fixture
def bibliography() -> BibliographyData:
    return bibliography_of("""
        @book{Thrun2005,
          title     = {Probabilistic Robotics},
          author    = {Thrun, Sebastian and Burgard, Wolfram and Fox, Dieter},
          publisher = {MIT Press},
          year      = {2005}
        }
        @book{Camacho2004,
          title     = {Model Predictive Control},
          author    = {Camacho, Eduardo F. and Bordons, Carlos},
          publisher = {Springer},
          year      = {2004}
        }
        @book{Bertsekas2017,
          title     = {Dynamic Programming and Optimal Control},
          author    = {Bertsekas, Dimitri P.},
          publisher = {Athena Scientific},
          year      = {2017}
        }
    """)


def bibliography_of(bibtex: str) -> BibliographyData:
    return parse_string(dedent(bibtex), "bibtex")


def citations_of(*keys: str) -> list[Citation]:
    return [Citation(link=Element("a"), key=key) for key in keys]


def test_that_citations_are_numbered_in_order_of_first_citation(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    page = read.page(
        docsite.content("\\bibliography"),
        citations=citations_of("Camacho2004", "Thrun2005", "Camacho2004"),
        bibliography=bibliography,
    )

    assert [citation.number for citation in page.citations] == [1, 2, 1]


def test_that_the_reference_list_contains_only_the_cited_papers_in_citation_order(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    page = read.page(
        docsite.content("\\bibliography"),
        citations=citations_of("Thrun2005", "Camacho2004"),
        bibliography=bibliography,
    )

    assert [(reference.key, reference.number) for reference in page.references] == [
        ("Thrun2005", 1),
        ("Camacho2004", 2),
    ]


def test_that_the_metadata_of_a_book_is_read_from_the_bibliography(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    page = read.page(
        docsite.content("\\bibliography"),
        citations=citations_of("Camacho2004"),
        bibliography=bibliography,
    )

    (reference,) = page.references
    assert reference.metadata == {
        "id": "Camacho2004",
        "type": "book",
        "author": [
            {"given": "Eduardo F.", "family": "Camacho"},
            {"given": "Carlos", "family": "Bordons"},
        ],
        "issued": {"date-parts": [[2004]]},
        "title": "Model Predictive Control",
        "publisher": "Springer",
    }


def test_that_a_preprint_is_identified_by_the_preprint_number_instead_of_the_url(
    read: CitationReader,
) -> None:
    page = read.page(
        docsite.content("\\bibliography"),
        citations=citations_of("Preprint2021"),
        bibliography=bibliography_of("""
            @misc{Preprint2021,
              title         = {A Preprint},
              author        = {Doe, Jane},
              year          = {2021},
              archiveprefix = {arXiv},
              eprint        = {2101.00001},
              url           = {https://arxiv.org/abs/2101.00001}
            }
        """),
    )

    (reference,) = page.references
    assert reference.metadata["number"] == "arXiv:2101.00001"
    assert "URL" not in reference.metadata


@mark.parametrize(
    ["fields", "links"],
    [
        (
            fields := "doi = {10.1000/a}, url = {https://example.org/a}",
            links := (
                ReferenceLink(text="10.1000/a", href="https://doi.org/10.1000/a"),
            ),
        ),
        (
            fields := "archiveprefix = {arXiv}, eprint = {2101.00001}, "
            "url = {https://arxiv.org/abs/2101.00001}",
            links := (
                ReferenceLink(
                    text="arXiv:2101.00001", href="https://arxiv.org/abs/2101.00001"
                ),
            ),
        ),
        (
            fields := "url = {https://example.org/a}",
            links := (
                ReferenceLink(
                    text="https://example.org/a", href="https://example.org/a"
                ),
            ),
        ),
        (
            fields := "note = {No link}",
            links := (),
        ),
    ],
)
def test_that_a_reference_links_to_the_most_persistent_identifier_of_the_paper(
    read: CitationReader, fields: str, links: tuple[ReferenceLink, ...]
) -> None:
    page = read.page(
        docsite.content("\\bibliography"),
        citations=citations_of("Paper2021"),
        bibliography=bibliography_of(
            "@misc{Paper2021, title = {A Paper}, author = {Doe, Jane}, "
            f"year = {{2021}}, {fields}}}"
        ),
    )

    (reference,) = page.references
    assert reference.links == links


def test_that_a_paragraph_is_a_marker_only_when_the_paragraph_contains_nothing_else(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    page = read.page(
        docsite.content("See \\bibliography for details.\n\n\\bibliography"),
        citations=citations_of("Thrun2005"),
        bibliography=bibliography,
    )

    assert docsite.texts_of(page.markers) == ["\\bibliography"]


def test_that_reading_fails_when_a_cited_key_is_not_in_the_bibliography(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    with raises(CitationError, match="'Missing2020' is not in the bibliography"):
        read.page(
            docsite.content("\\bibliography"),
            citations=citations_of("Missing2020"),
            bibliography=bibliography,
        )


def test_that_reading_fails_when_a_page_cites_without_a_bibliography_marker(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    with raises(CitationError, match="no '\\\\bibliography' paragraph"):
        read.page(
            docsite.content("Cited."),
            citations=citations_of("Thrun2005"),
            bibliography=bibliography,
        )


def test_that_reading_fails_when_a_page_has_a_bibliography_marker_but_cites_nothing(
    read: CitationReader, bibliography: BibliographyData
) -> None:
    with raises(CitationError, match="cites nothing"):
        read.page(
            docsite.content("\\bibliography"),
            citations=citations_of(),
            bibliography=bibliography,
        )
