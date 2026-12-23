import re
from xml.etree.ElementTree import Element

from docs.extensions import (
    EquationBlock,
    EquationConfig,
    EquationContent,
    EquationError,
    EquationReader,
)

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def read() -> EquationReader:
    return EquationReader(EquationConfig(tag="faran-equation", id_prefix="equation-"))


def equation(id: str, content: str = "$$\nx = y\n$$") -> str:
    return f"/// equation | {id}\n\n{content}\n\n///\n\n"


def page_of(*parts: str) -> Element:
    return docsite.page("".join(parts), blocks=[EquationBlock])


def test_that_equations_are_numbered_in_page_order(read: EquationReader) -> None:
    page = read.page(page_of(equation("equation-a"), equation("equation-b")))

    assert {each.id: each.number for each in page.equations} == {
        "equation-a": 1,
        "equation-b": 2,
    }


def test_that_an_empty_reference_gets_the_number_of_the_equation(
    read: EquationReader,
) -> None:
    page = read.page(
        page_of(
            equation("equation-a"),
            equation("equation-b"),
            "See equation [](#equation-b).",
        )
    )

    assert [reference.number for reference in page.empty_references] == [2]


def test_that_a_reference_with_text_gets_no_number(read: EquationReader) -> None:
    page = read.page(
        page_of(equation("equation-a"), "See [the first equation](#equation-a).")
    )

    assert page.empty_references == ()


def test_that_references_to_other_targets_are_ignored(read: EquationReader) -> None:
    page = read.page(page_of(equation("equation-a"), "See line [](#line-rollouts)."))

    assert page.empty_references == ()


def test_that_reading_fails_when_an_empty_reference_has_no_target(
    read: EquationReader,
) -> None:
    with raises(EquationError, match=re.escape("but the page has only #equation-a.")):
        read.page(page_of(equation("equation-a"), "See equation [](#equation-b)."))


def test_that_a_paragraph_in_an_equation_is_other_content(read: EquationReader) -> None:
    page = read.page(
        page_of(
            equation(
                "equation-a",
                "$$\nx = y\n$$\n\n- $x$ is the state.\n\nWhere y is the reference.",
            )
        )
    )

    (equation_a,) = page.equations
    formula, symbols, note = equation_a.block
    assert equation_a.content == EquationContent(
        formula=formula, symbol_lists=(symbols,), other_content=(note,)
    )


@mark.parametrize(
    ["content", "problem"],
    [
        (
            content := "- $x$ is the state.",
            problem := "to contain one display formula, but the equation contains 0",
        ),
        (
            content := "$$\nx = y\n$$\n\n$$\ny = z\n$$",
            problem := "to contain one display formula, but the equation contains 2",
        ),
        (
            content := "$$\nx = y\n$$\n\n- The state $x$.",
            problem := "to start with inline math",
        ),
    ],
)
def test_that_reading_fails_when_the_content_is_invalid(
    read: EquationReader, content: str, problem: str
) -> None:
    with raises(EquationError, match=problem):
        read.page(page_of(equation("equation-a", content)))
