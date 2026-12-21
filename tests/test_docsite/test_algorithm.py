import re
from textwrap import dedent

from docs.extensions.algorithm import (
    AlgorithmConfig,
    AlgorithmError,
    AlgorithmParser,
    Content,
)

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def parse() -> AlgorithmParser:
    return AlgorithmParser(
        AlgorithmConfig(
            tag="test-algorithm",
            algorithm_prefix="algorithm-",
            line_prefix="line-",
            input_paragraph="Input",
            output_paragraph="Output",
            line_id=re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$"),
        )
    )


def algorithm_content(
    lines: str,
    *,
    inputs: str = "- $t$ is the time.",
    outputs: str = "- $x$ is the result.",
) -> str:
    return "\n\n".join([dedent(lines).strip(), "Input", inputs, "Output", outputs])


def parsed_from(markdown: str, parse: AlgorithmParser) -> Content:
    return parse.content(docsite.content(markdown), algorithm="algorithm-a")


def test_that_lines_are_numbered_in_order_and_stages_are_not(
    parse: AlgorithmParser,
) -> None:
    parsed = parsed_from(
        algorithm_content("""
            1. **for** $t$ {#line-for}

                1. *Stage*

                    1. $x \\gets y$ {#line-assign}

            1. **return** $x$ {#line-return}
        """),
        parse,
    )

    assert {line.id: line.number for line in parsed.lines} == {
        "line-for": 1,
        "line-assign": 2,
        "line-return": 3,
    }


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
def test_that_parsing_fails_when_the_id_or_the_name_is_invalid(
    parse: AlgorithmParser, algorithm: str, name: str, problem: str
) -> None:
    with raises(AlgorithmError, match=problem):
        parse.algorithm(algorithm, name=name)


@mark.parametrize(
    ["markdown", "problem"],
    [
        (
            markdown := algorithm_content("1. $a$").replace("Output", "Result"),
            problem := "the paragraph 'Output'",
        ),
        (
            markdown := algorithm_content("1. $a$", inputs="- The time $t$."),
            problem := "to start with inline math",
        ),
        (
            markdown := algorithm_content("""
                1. *Stage*

                    A note of the stage.

                    1. $a$
            """),
            problem := "only the name of the stage and a numbered list of lines",
        ),
        (
            markdown := algorithm_content("1. $a$ {#gains}"),
            problem := "to start with 'line-'",
        ),
    ],
)
def test_that_parsing_fails_when_the_content_is_invalid(
    parse: AlgorithmParser, markdown: str, problem: str
) -> None:
    with raises(AlgorithmError, match=problem):
        parsed_from(markdown, parse)


@mark.parametrize(
    ["href", "is_reference"],
    [
        (href := "#algorithm-mppi", is_reference := True),
        (href := "#line-rollouts", is_reference := True),
        (href := "#equation-mpc", is_reference := False),
    ],
)
def test_that_links_to_algorithms_and_lines_are_references(
    parse: AlgorithmParser, href: str, is_reference: bool
) -> None:
    assert parse.is_reference(href) is is_reference


def test_that_the_error_for_a_missing_target_names_the_available_targets(
    parse: AlgorithmParser,
) -> None:
    error = parse.missing_target("#line-b", ["#line-a"])

    assert str(error) == (
        "Expected the reference '#line-b' to link to an algorithm or a line on the "
        "same page, but the page has only #line-a."
    )
