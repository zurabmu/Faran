from docs.extensions.citations import generate

from pybtex.database import parse_string
from tests.test_docsite.dsl import docsite


def test_that_a_citation_links_to_the_reference_of_the_key() -> None:
    assert docsite.rendered(generate.citation("Thrun2005").build()) == (
        '<faran-citation><a class="faran-citation" href="#reference-Thrun2005"></a>'
        "</faran-citation>"
    )


def test_that_each_reference_has_its_label_and_its_ieee_text() -> None:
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
