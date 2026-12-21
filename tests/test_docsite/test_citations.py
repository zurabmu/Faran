from pathlib import Path

from docs.extensions import CitationError, CitationExtension
from docs.extensions.citations import CitationConfig, CitationParser

from markdown import Markdown
from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def bib_file(tmp_path: Path) -> Path:
    _ = (path := tmp_path / "references.bib").write_text(
        """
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
        """,
        encoding="utf-8",
    )
    return path


@fixture
def parse() -> CitationParser:
    return CitationParser(
        CitationConfig(
            tag="test-citation",
            reference_prefix="reference-",
            bibliography_marker="\\bibliography",
        )
    )


def render(page: str, bib_file: Path) -> str:
    return Markdown(extensions=[CitationExtension(bib_file=str(bib_file))]).convert(
        page
    )


def test_that_citations_are_numbered_in_order_of_first_citation(
    bib_file: Path,
) -> None:
    html = render(
        "First[@Camacho2004], then[@Thrun2005], again[@Camacho2004].\n\n\\bibliography",
        bib_file,
    )

    assert docsite.links_of(docsite.page(html)) == {
        "#reference-Camacho2004": "[1]",
        "#reference-Thrun2005": "[2]",
    }


def test_that_only_cited_references_are_in_the_bibliography(bib_file: Path) -> None:
    html = render("Cited[@Thrun2005].\n\n\\bibliography", bib_file)

    assert "Probabilistic Robotics" in html
    assert "Model Predictive Control" not in html


@mark.parametrize(
    "page",
    [
        page := "Cited[@Thrun2005].\n\n```\n[@Camacho2004]\n```\n\n\\bibliography",
        page := "Cited[@Thrun2005] with `[@Camacho2004]`.\n\n\\bibliography",
    ],
)
def test_that_citations_inside_code_are_not_replaced(page: str, bib_file: Path) -> None:
    assert "[@Camacho2004]" in render(page, bib_file)


def test_that_conversion_fails_when_a_cited_key_is_not_in_the_bibliography(
    bib_file: Path,
) -> None:
    with raises(CitationError, match="Missing2020"):
        _ = render("Cited[@Missing2020].\n\n\\bibliography", bib_file)


def test_that_conversion_fails_when_a_page_cites_without_a_bibliography_paragraph(
    bib_file: Path,
) -> None:
    with raises(CitationError, match="no '\\\\bibliography' paragraph"):
        _ = render("Cited[@Thrun2005].", bib_file)


def test_that_a_paragraph_is_a_marker_only_when_it_contains_nothing_but_the_marker(
    parse: CitationParser,
) -> None:
    page = docsite.content("See \\bibliography for details.\n\n\\bibliography")

    markers = parse.bibliography_markers(page, cited=["Thrun2005"])

    assert docsite.texts_of(markers) == ["\\bibliography"]


def test_that_parsing_fails_when_a_page_has_a_bibliography_marker_but_cites_nothing(
    parse: CitationParser,
) -> None:
    with raises(CitationError, match="cites nothing"):
        parse.bibliography_markers(docsite.content("\\bibliography"), cited=[])
