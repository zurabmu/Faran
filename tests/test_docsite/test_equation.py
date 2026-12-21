import re

from docs.extensions.equation import EquationConfig, EquationError, EquationReader

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def read() -> EquationReader:
    return EquationReader(EquationConfig(tag="test-equation", id_prefix="equation-"))


def test_that_equations_are_numbered_in_page_order(read: EquationReader) -> None:
    page = read.page(
        [
            ("equation-a", docsite.content("$$\nx = y\n$$")),
            ("equation-b", docsite.content("$$\ny = z\n$$")),
        ],
        root=docsite.content(""),
    )

    assert {equation.id: equation.number for equation in page.equations} == {
        "equation-a": 1,
        "equation-b": 2,
    }


def test_that_an_empty_reference_gets_the_number_of_the_equation(
    read: EquationReader,
) -> None:
    page = read.page(
        [
            ("equation-a", docsite.content("$$\nx = y\n$$")),
            ("equation-b", docsite.content("$$\ny = z\n$$")),
        ],
        root=docsite.content("See equation [](#equation-b)."),
    )

    assert [reference.number for reference in page.references] == [2]


def test_that_a_reference_with_text_gets_no_number(read: EquationReader) -> None:
    page = read.page(
        [("equation-a", docsite.content("$$\nx = y\n$$"))],
        root=docsite.content("See [the first equation](#equation-a)."),
    )

    assert page.references == ()


def test_that_links_to_other_targets_are_not_references(read: EquationReader) -> None:
    page = read.page(
        [("equation-a", docsite.content("$$\nx = y\n$$"))],
        root=docsite.content("See line [](#line-rollouts)."),
    )

    assert page.references == ()


def test_that_reading_fails_when_a_reference_has_no_target(
    read: EquationReader,
) -> None:
    with raises(EquationError, match=re.escape("but the page has only #equation-a.")):
        read.page(
            [("equation-a", docsite.content("$$\nx = y\n$$"))],
            root=docsite.content("See equation [](#equation-b)."),
        )


def test_that_content_other_than_the_formula_and_the_symbols_is_kept(
    read: EquationReader,
) -> None:
    page = read.page(
        [("equation-a", docsite.content("$$\nx = y\n$$\n\nWhere y is the state."))],
        root=docsite.content(""),
    )

    (equation,) = page.equations
    assert equation.content.symbol_lists == ()
    assert docsite.texts_of(equation.content.other_content) == ["Where y is the state."]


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
def test_that_reading_fails_when_the_content_is_invalid(
    read: EquationReader, markdown: str, problem: str
) -> None:
    with raises(EquationError, match=problem):
        read.page([("equation-a", docsite.content(markdown))], root=docsite.content(""))
