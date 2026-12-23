import re
from textwrap import dedent, indent
from xml.etree.ElementTree import Element

from docs.extensions import (
    AlgorithmBlock,
    AlgorithmConfig,
    AlgorithmError,
    AlgorithmReader,
)

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def read() -> AlgorithmReader:
    return AlgorithmReader(
        AlgorithmConfig(
            tag="faran-algorithm",
            algorithm_prefix="algorithm-",
            line_prefix="line-",
            input_paragraph="Input",
            output_paragraph="Output",
            line_marks=re.compile(
                r"\s*\{(?P<backend>[^\s{}#]*)\s*(?:#(?P<id>[^\s{}]*))?\}\s*$"
            ),
            backends=("NumPy", "JAX"),
        )
    )


def algorithm(
    id: str,
    lines: str,
    *,
    name: str = "A step",
    inputs: str = "- $t$ is the time.",
    outputs: str = "- $x$ is the result.",
) -> str:
    options = indent(f"name: {name}", "    ") if name else ""
    content = "\n\n".join([dedent(lines).strip(), "Input", inputs, "Output", outputs])
    return f"/// algorithm | {id}\n{options}\n\n{content}\n\n///\n\n"


def page_of(*parts: str) -> Element:
    return docsite.page("".join(parts), blocks=[AlgorithmBlock])


def test_that_lines_are_numbered_in_order_and_stages_are_not(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        page_of(
            algorithm(
                "algorithm-a",
                """
                1. **for** $t$ {#line-for}

                    1. *Stage*

                        1. $x \\gets y$ {#line-assign}

                1. **return** $x$ {#line-return}
                """,
            )
        )
    )

    (algorithm_a,) = page.algorithms
    assert {
        line.id: line.numbers_by_backend["NumPy"] for line in algorithm_a.content.lines
    } == {
        "line-for": 1,
        "line-assign": 2,
        "line-return": 3,
    }


def test_that_lines_are_numbered_separately_for_each_backend(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        page_of(
            algorithm(
                "algorithm-a",
                """
                1. $x \\gets y$ {#line-shared}

                1. $x \\gets x + 1$ {NumPy #line-numpy}

                1. **for** $t$ {JAX #line-loop}

                    1. $x \\gets 2 x$ {#line-in-loop}

                1. **return** $x$ {#line-return}
                """,
            )
        )
    )

    (algorithm_a,) = page.algorithms
    assert {
        line.id: dict(line.numbers_by_backend) for line in algorithm_a.content.lines
    } == {
        "line-shared": {"NumPy": 1, "JAX": 1},
        "line-numpy": {"NumPy": 2},
        "line-loop": {"JAX": 2},
        "line-in-loop": {"JAX": 3},
        "line-return": {"NumPy": 3, "JAX": 4},
    }


def test_that_algorithms_are_numbered_in_page_order(read: AlgorithmReader) -> None:
    page = read.page(
        page_of(algorithm("algorithm-a", "1. $a$"), algorithm("algorithm-b", "1. $b$"))
    )

    assert {each.id: each.number for each in page.algorithms} == {
        "algorithm-a": 1,
        "algorithm-b": 2,
    }


def test_that_an_empty_reference_gets_the_number_of_the_target(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        page_of(
            algorithm("algorithm-a", "1. $a$"),
            algorithm(
                "algorithm-b", "1. $x \\gets y$\n1. **return** $x$ {#line-return}"
            ),
            "Line [](#line-return) of algorithm [](#algorithm-a).",
        )
    )

    assert [reference.number for reference in page.empty_references] == [2, 1]


@mark.parametrize(
    "lines",
    [
        lines := "1. $a$ {#line-a}",
        lines := "1. $a$ {JAX #line-a}",
    ],
)
def test_that_a_reference_with_text_gets_no_number(
    read: AlgorithmReader, lines: str
) -> None:
    page = read.page(
        page_of(algorithm("algorithm-a", lines), "See [the first line](#line-a).")
    )

    assert page.empty_references == ()


def test_that_a_link_with_text_can_target_a_heading_whose_id_starts_with_the_line_prefix(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        page_of(
            algorithm("algorithm-a", "1. $a$ {#line-a}"),
            "## Line search\n\nSee [the line search](#line-search).",
        )
    )

    assert page.empty_references == ()


def test_that_references_to_other_targets_are_ignored(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        page_of(algorithm("algorithm-a", "1. $a$"), "See equation [](#equation-mpc).")
    )

    assert page.empty_references == ()


@mark.parametrize(
    "markdown",
    [
        markdown := "See line [](#line-b).",
        markdown := "See line [](other.md#line-a).",
    ],
)
def test_that_reading_fails_when_an_empty_reference_has_no_target(
    read: AlgorithmReader, markdown: str
) -> None:
    problem = "but the page has only #algorithm-a, #line-a."
    with raises(AlgorithmError, match=re.escape(problem)):
        read.page(page_of(algorithm("algorithm-a", "1. $a$ {#line-a}"), markdown))


@mark.parametrize(
    ["markdown", "problem"],
    [
        (
            markdown := algorithm("mppi", "1. $a$"),
            problem := "to start with 'algorithm-'",
        ),
        (
            markdown := algorithm("algorithm-a", "1. $a$", name=""),
            problem := "to have a name",
        ),
        (
            markdown := algorithm("algorithm-a", "1. $a$").replace("Output", "Result"),
            problem := "the paragraph 'Output'",
        ),
        (
            markdown := algorithm("algorithm-a", "1. $a$", inputs="- The time $t$."),
            problem := "to start with inline math",
        ),
        (
            markdown := algorithm(
                "algorithm-a",
                """
                1. *Stage*

                    A note of the stage.

                    1. $a$
                """,
            ),
            problem := "only the name of the stage and a numbered list of lines",
        ),
        (
            markdown := algorithm("algorithm-a", "1. $a$ {#gains}"),
            problem := "to start with 'line-'",
        ),
        (
            markdown := algorithm("algorithm-a", "1. $a$ {Numpy}"),
            problem := "to be one of NumPy, JAX, but the backend is 'Numpy'",
        ),
        (
            markdown := algorithm(
                "algorithm-a",
                """
                1. **for** $t$ {JAX}

                    1. $a$ {NumPy}
                """,
            ),
            problem := "to have the backend of the enclosing line",
        ),
    ],
)
def test_that_reading_fails_when_an_algorithm_is_invalid(
    read: AlgorithmReader, markdown: str, problem: str
) -> None:
    with raises(AlgorithmError, match=problem):
        read.page(page_of(markdown))


def test_that_reading_fails_when_an_empty_reference_refers_to_a_line_numbered_differently_in_the_backends(
    read: AlgorithmReader,
) -> None:
    problem = "to have the same number in each of NumPy, JAX"
    with raises(AlgorithmError, match=problem):
        read.page(
            page_of(
                algorithm("algorithm-a", "1. $a$ {NumPy}\n1. $b$ {#line-b}"),
                "See line [](#line-b).",
            )
        )
