from xml.etree.ElementTree import Element

from docs.extensions.equation import Content, generate

from tests.test_docsite.dsl import docsite


def test_that_the_formula_and_the_lists_of_symbols_are_put_in_slots() -> None:
    content = Content(
        formula=Element("div"), symbol_lists=(Element("ul"),), other_content=()
    )

    assert [docsite.rendered(part.build()) for part in generate.parts(content)] == [
        '<div slot="formula"></div>',
        '<ul slot="symbols"></ul>',
    ]
