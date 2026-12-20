from xml.etree.ElementTree import Element

from docs.extensions.equation import Content, EquationConfig, EquationGenerator

from pytest import fixture

from tests.test_docsite.dsl import docsite


@fixture
def config() -> EquationConfig:
    return EquationConfig(tag="test-equation", id_prefix="equation-")


@fixture
def generate(config: EquationConfig) -> EquationGenerator:
    return EquationGenerator(config)


def test_that_the_formula_and_the_lists_of_symbols_are_put_in_slots(
    generate: EquationGenerator,
) -> None:
    content = Content(
        formula=Element("div"), symbol_lists=(Element("ul"),), other_content=()
    )

    assert [docsite.rendered(part.build()) for part in generate.parts(content)] == [
        '<div slot="formula"></div>',
        '<ul slot="symbols"></ul>',
    ]
