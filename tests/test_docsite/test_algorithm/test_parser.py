import re
from xml.etree.ElementTree import Element

from docs.extensions.algorithm import (
    Algorithm,
    AlgorithmConfig,
    AlgorithmError,
    AlgorithmGenerator,
    AlgorithmParser,
    Content,
)

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def config() -> AlgorithmConfig:
    return AlgorithmConfig(
        tag="test-algorithm",
        algorithm_prefix="algorithm-",
        line_prefix="line-",
        input_paragraph="Input",
        output_paragraph="Output",
        line_id=re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$"),
    )


@fixture
def parse(config: AlgorithmConfig) -> AlgorithmParser:
    return AlgorithmParser(config)


@fixture
def generate(config: AlgorithmConfig) -> AlgorithmGenerator:
    return AlgorithmGenerator(config)


def parsed_from(markdown: str, parse: AlgorithmParser) -> Content:
    return parse.content(docsite.content(markdown), algorithm="algorithm-a")


def test_that_the_id_and_the_name_of_an_algorithm_are_read(
    parse: AlgorithmParser,
) -> None:
    assert parse.algorithm("algorithm-a", name="A step") == Algorithm(
        id="algorithm-a", name="A step"
    )


def test_that_parsing_fails_when_the_id_does_not_start_with_algorithm(
    parse: AlgorithmParser,
) -> None:
    with raises(AlgorithmError, match="to start with 'algorithm-'"):
        parse.algorithm("mppi", name="A step")


def test_that_the_lists_of_inputs_and_outputs_are_read(parse: AlgorithmParser) -> None:
    parsed = parsed_from(
        docsite.algorithm_content(
            "1. **return** $x$",
            inputs="- $t$ is the time.\n- $s$ is the state.",
            outputs="- $x$ is the result.",
        ),
        parse,
    )

    assert docsite.texts_of(list(parsed.input_list)) == [
        "\\(t\\) is the time.",
        "\\(s\\) is the state.",
    ]
    assert docsite.texts_of(list(parsed.output_list)) == ["\\(x\\) is the result."]


def test_that_the_id_of_a_line_is_taken_from_the_text_of_the_line(
    parse: AlgorithmParser,
) -> None:
    (line,) = parsed_from(
        docsite.algorithm_content("1. **return** $x$ {#line-return}"), parse
    ).lines

    assert line.id == "line-return"
    assert docsite.texts_of([line.item]) == ["return \\(x\\)"]


def test_that_a_line_without_an_id_has_no_id(parse: AlgorithmParser) -> None:
    (line,) = parsed_from(docsite.algorithm_content("1. **return** $x$"), parse).lines

    assert line.id == ""


def test_that_the_line_of_an_item_without_a_note_is_a_paragraph(
    parse: AlgorithmParser,
) -> None:
    parsed = parsed_from(
        docsite.algorithm_content("""
            1. **repeat** $I$ times
                1. $x \\gets y$
        """),
        parse,
    )

    first = parsed.lines[0].item
    assert [child.tag for child in first] == ["p", "ol"]


@mark.parametrize(
    ["markdown", "problem"],
    [
        (
            markdown := docsite.algorithm_content("1. $a$", inputs="- The time $t$."),
            problem := "to start with inline math",
        ),
        (
            markdown := docsite.algorithm_content("""
                1. *Stage*

                    A note of the stage.

                    1. $a$
            """),
            problem := "only the name of the stage and a numbered list of lines",
        ),
        (
            markdown := docsite.algorithm_content("1. $a$ {#gains}"),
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


def test_that_the_algorithms_of_a_page_are_found_in_page_order(
    generate: AlgorithmGenerator, parse: AlgorithmParser
) -> None:
    page = Element("div")
    page.extend(
        generate.algorithm(Algorithm(id=id, name="A step")).build()
        for id in ["algorithm-a", "algorithm-b"]
    )

    assert [algorithm.get("id") for algorithm in parse.algorithms_in(page)] == [
        "algorithm-a",
        "algorithm-b",
    ]


def test_that_the_error_for_a_missing_target_names_the_available_targets(
    parse: AlgorithmParser,
) -> None:
    error = parse.missing_target("#line-b", ["#line-a"])

    assert str(error) == (
        "Expected the reference '#line-b' to link to an algorithm or a line on the "
        "same page, but the page has only #line-a."
    )
