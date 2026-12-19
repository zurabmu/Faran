from xml.etree.ElementTree import Element

from docs.extensions.equation import Content, generate

from tests.test_docsite.dsl import docsite


def test_that_an_equation_has_its_id() -> None:
    assert (
        docsite.rendered(generate.equation("equation-a").build())
        == '<faran-equation id="equation-a"></faran-equation>'
    )


def test_that_the_formula_and_the_lists_of_symbols_are_put_in_slots() -> None:
    content = Content(
        formula=Element("div"), symbol_lists=(Element("ul"),), other_content=()
    )

    assert [docsite.rendered(part.build()) for part in generate.parts(content)] == [
        '<div slot="formula"></div>',
        '<ul slot="symbols"></ul>',
    ]


def test_that_a_numbered_equation_has_its_number_in_parentheses() -> None:
    assert generate.numbered(2) == {"number": "(2)"}
