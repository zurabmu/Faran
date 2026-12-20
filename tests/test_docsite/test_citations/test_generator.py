from docs.extensions.citations import CitationConfig, CitationGenerator

from pytest import fixture

from pybtex.database import parse_string
from tests.test_docsite.dsl import docsite


@fixture
def config() -> CitationConfig:
    return CitationConfig(
        tag="test-citation",
        reference_prefix="reference-",
        bibliography_marker="\\bibliography",
    )


@fixture
def generate(config: CitationConfig) -> CitationGenerator:
    return CitationGenerator(config)


def test_that_each_reference_has_its_label_and_its_ieee_text(
    generate: CitationGenerator,
) -> None:
    bibliography = parse_string(
        """
        @book{Thrun2005,
          title     = {Probabilistic Robotics},
          author    = {Thrun, Sebastian and Burgard, Wolfram and Fox, Dieter},
          publisher = {MIT Press},
          year      = {2005}
        }
        """,
        "bibtex",
    )

    references = generate.reference_list({"Thrun2005": 1}, bibliography=bibliography)

    assert docsite.rendered(references.build()) == (
        '<ol class="faran-references"><li id="reference-Thrun2005">'
        '<span class="faran-reference__label">[1]</span>'
        '<span class="faran-reference__text">S. Thrun, W. Burgard, and D. Fox, '
        "<i>Probabilistic Robotics</i>. MIT Press, 2005.</span></li></ol>"
    )
