import re
from textwrap import dedent
from xml.etree.ElementTree import Element

from docs.extensions.algorithm import AlgorithmConfig, AlgorithmError, AlgorithmReader

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def read() -> AlgorithmReader:
    return AlgorithmReader(
        AlgorithmConfig(
            tag="test-algorithm",
            algorithm_prefix="algorithm-",
            line_prefix="line-",
            input_paragraph="Input",
            output_paragraph="Output",
            line_id=re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$"),
        )
    )


def content(
    lines: str,
    *,
    inputs: str = "- $t$ is the time.",
    outputs: str = "- $x$ is the result.",
) -> Element:
    return docsite.content(
        "\n\n".join([dedent(lines).strip(), "Input", inputs, "Output", outputs])
    )


def test_that_lines_are_numbered_in_order_and_stages_are_not(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        [
            (
                "algorithm-a",
                content("""
                    1. **for** $t$ {#line-for}

                        1. *Stage*

                            1. $x \\gets y$ {#line-assign}

                    1. **return** $x$ {#line-return}
                """),
            )
        ],
        root=docsite.content(""),
    )

    (algorithm,) = page.algorithms
    assert {line.id: line.number for line in algorithm.content.lines} == {
        "line-for": 1,
        "line-assign": 2,
        "line-return": 3,
    }


def test_that_algorithms_are_numbered_in_page_order(read: AlgorithmReader) -> None:
    page = read.page(
        [("algorithm-a", content("1. $a$")), ("algorithm-b", content("1. $b$"))],
        root=docsite.content(""),
    )

    assert {algorithm.id: algorithm.number for algorithm in page.algorithms} == {
        "algorithm-a": 1,
        "algorithm-b": 2,
    }


def test_that_an_empty_reference_gets_the_number_of_the_target(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        [
            ("algorithm-a", content("1. $a$")),
            (
                "algorithm-b",
                content("1. $x \\gets y$\n1. **return** $x$ {#line-return}"),
            ),
        ],
        root=docsite.content("Line [](#line-return) of algorithm [](#algorithm-a)."),
    )

    assert [reference.number for reference in page.references] == [2, 1]


def test_that_a_reference_with_text_gets_no_number(read: AlgorithmReader) -> None:
    page = read.page(
        [("algorithm-a", content("1. $a$ {#line-a}"))],
        root=docsite.content("See [the first line](#line-a)."),
    )

    assert page.references == ()


def test_that_links_to_other_targets_are_not_references(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        [("algorithm-a", content("1. $a$"))],
        root=docsite.content("See equation [](#equation-mpc)."),
    )

    assert page.references == ()


def test_that_the_id_of_a_line_is_taken_out_of_the_text_of_the_line(
    read: AlgorithmReader,
) -> None:
    page = read.page(
        [("algorithm-a", content("1. **return** result {#line-return}"))],
        root=docsite.content(""),
    )

    (algorithm,) = page.algorithms
    (line,) = algorithm.content.lines
    assert docsite.texts_of([line.item]) == ["return result"]


@mark.parametrize(
    "markdown",
    [
        markdown := "See line [](#line-b).",
        markdown := "See [the second line](#line-b).",
    ],
)
def test_that_reading_fails_when_a_reference_has_no_target(
    read: AlgorithmReader, markdown: str
) -> None:
    problem = "but the page has only #algorithm-a, #line-a."
    with raises(AlgorithmError, match=re.escape(problem)):
        read.page(
            [("algorithm-a", content("1. $a$ {#line-a}"))],
            root=docsite.content(markdown),
        )


@mark.parametrize(
    ["algorithm", "name", "problem"],
    [
        (
            algorithm := "mppi",
            name := "A step",
            problem := "to start with 'algorithm-'",
        ),
        (
            algorithm := "algorithm-a",
            name := "",
            problem := "to have a name",
        ),
    ],
)
def test_that_reading_fails_when_the_id_or_the_name_is_invalid(
    read: AlgorithmReader, algorithm: str, name: str, problem: str
) -> None:
    with raises(AlgorithmError, match=problem):
        read.algorithm(algorithm, name=name)


@mark.parametrize(
    ["block", "problem"],
    [
        (
            block := docsite.content(
                "1. $a$\n\nInput\n\n- $t$ is the time.\n\nResult\n\n- $x$ is the result."
            ),
            problem := "the paragraph 'Output'",
        ),
        (
            block := content("1. $a$", inputs="- The time $t$."),
            problem := "to start with inline math",
        ),
        (
            block := content("""
                1. *Stage*

                    A note of the stage.

                    1. $a$
            """),
            problem := "only the name of the stage and a numbered list of lines",
        ),
        (
            block := content("1. $a$ {#gains}"),
            problem := "to start with 'line-'",
        ),
    ],
)
def test_that_reading_fails_when_the_content_is_invalid(
    read: AlgorithmReader, block: Element, problem: str
) -> None:
    with raises(AlgorithmError, match=problem):
        read.page([("algorithm-a", block)], root=docsite.content(""))
