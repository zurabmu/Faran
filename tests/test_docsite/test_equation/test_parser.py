from xml.etree.ElementTree import Element

from docs.extensions.equation import (
    EquationConfig,
    EquationError,
    EquationGenerator,
    EquationParser,
)

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def config() -> EquationConfig:
    return EquationConfig(tag="test-equation", id_prefix="equation-")


@fixture
def parse(config: EquationConfig) -> EquationParser:
    return EquationParser(config)


@fixture
def generate(config: EquationConfig) -> EquationGenerator:
    return EquationGenerator(config)


def test_that_the_formula_and_the_lists_of_symbols_are_read(
    parse: EquationParser,
) -> None:
    parsed = parse.content(
        docsite.content("$$\nx = y\n$$\n\n- $x$ is the state."), equation="equation-a"
    )

    assert docsite.texts_of([parsed.formula]) == ["\\[\nx = y\n\\]"]
    assert docsite.texts_of(parsed.symbol_lists) == ["\\(x\\) is the state."]


def test_that_content_other_than_the_formula_and_the_symbols_is_kept(
    parse: EquationParser,
) -> None:
    parsed = parse.content(
        docsite.content("$$\nx = y\n$$\n\nWhere $x$ is the state."),
        equation="equation-a",
    )

    assert parsed.symbol_lists == ()
    assert docsite.texts_of(parsed.other_content) == ["Where \\(x\\) is the state."]


@mark.parametrize(
    ["markdown", "problem"],
    [
        (
            markdown := "- $x$ is the state.",
            problem := "to contain one display formula, but the equation contains 0",
        ),
        (
            markdown := "$$\nx = y\n$$\n\n$$\ny = z\n$$",
            problem := "to contain one display formula, but the equation contains 2",
        ),
        (
            markdown := "$$\nx = y\n$$\n\n- The state $x$.",
            problem := "to start with inline math",
        ),
    ],
)
def test_that_parsing_fails_when_the_content_is_invalid(
    parse: EquationParser, markdown: str, problem: str
) -> None:
    with raises(EquationError, match=problem):
        parse.content(docsite.content(markdown), equation="equation-a")


def test_that_the_equations_of_a_page_are_found_in_page_order(
    generate: EquationGenerator, parse: EquationParser
) -> None:
    page = Element("div")
    page.extend(generate.equation(id).build() for id in ["equation-a", "equation-b"])

    assert [equation.get("id") for equation in parse.equations_in(page)] == [
        "equation-a",
        "equation-b",
    ]


@mark.parametrize(
    ["href", "is_reference"],
    [
        (href := "#equation-mpc", is_reference := True),
        (href := "#line-rollouts", is_reference := False),
    ],
)
def test_that_links_to_equations_are_references(
    parse: EquationParser, href: str, is_reference: bool
) -> None:
    assert parse.is_reference(href) is is_reference


def test_that_the_error_for_a_missing_target_names_the_available_targets(
    parse: EquationParser,
) -> None:
    error = parse.missing_target("#equation-b", ["#equation-a"])

    assert str(error) == (
        "Expected the equation reference '#equation-b' to link to an equation on the "
        "same page, but the page has only #equation-a."
    )
