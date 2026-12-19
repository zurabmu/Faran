from xml.etree.ElementTree import Element

from docs.extensions.docsmap import generate

from tests.test_docsite.dsl import docsite


def test_that_the_block_is_a_docs_map_container() -> None:
    assert (
        docsite.rendered(generate.block().build())
        == '<div class="faran-docs-map"></div>'
    )


def test_that_the_map_contains_the_destinations() -> None:
    assert (
        docsite.rendered(generate.docs_map(Element("ul")).build())
        == "<faran-docs-map><ul></ul></faran-docs-map>"
    )
