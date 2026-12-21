import re
from textwrap import dedent, indent
from xml.etree.ElementTree import Element

from docs.extensions import AlgorithmError, AlgorithmExtension
from docs.extensions.algorithm import AlgorithmConfig, AlgorithmParser, Content

from markdown import Markdown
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


def algorithm(lines: str, *, id: str = "algorithm-a", name: str = "A step") -> str:
    options = indent(f"name: {name}\n", "    ") if name else ""
    return f"/// algorithm | {id}\n{options}\n{algorithm_content(lines)}\n\n///\n\n"


def converted(markdown: str) -> Element:
    return docsite.page(
        Markdown(
            extensions=[AlgorithmExtension(), "pymdownx.arithmatex"],
            extension_configs={"pymdownx.arithmatex": {"generic": True}},
        ).convert(markdown)
    )


def steps_of(page: Element) -> list[str]:
    return [
        item.get("number", "stage")
        for item in page.iter("li")
        if item.get("number") is not None or item.get("stage") is not None
    ]


def parsed_from(markdown: str, parse: AlgorithmParser) -> Content:
    return parse.content(docsite.content(markdown), algorithm="algorithm-a")


def test_that_lines_are_numbered_in_order_and_stages_are_not() -> None:
    page = converted(
        algorithm("""
            1. **for** $t$

                1. *Stage*

                    1. $x \\gets y$

            1. **return** $x$
        """)
    )

    assert steps_of(page) == ["1", "stage", "2", "3"]


def test_that_the_text_of_a_reference_is_the_number_of_the_target() -> None:
    page = converted(
        algorithm("1. $a$", id="algorithm-first")
        + algorithm(
            """
            1. $x \\gets y$
            1. **return** $x$ {#line-return}
            """,
            id="algorithm-second",
        )
        + "Line [](#line-return) of algorithm [](#algorithm-second)."
    )

    assert docsite.links_of(page) == {"#line-return": "2", "#algorithm-second": "2"}


def test_that_the_text_of_a_link_to_a_line_is_kept_when_the_link_has_text() -> None:
    page = converted(algorithm("1. $a$ {#line-a}") + "See [the first line](#line-a).")

    assert docsite.links_of(page) == {"#line-a": "the first line"}


@mark.parametrize(
    ["markdown", "problem"],
    [
        (
            markdown := algorithm("1. $a$", name=""),
            problem := "to have a name",
        ),
        (
            markdown := algorithm("1. $a$").replace("Output", "Result"),
            problem := "the paragraph 'Output'",
        ),
        (
            markdown := algorithm("1. $a$") + "See line [](#line-missing).",
            problem := "to link to an algorithm or a line on the same page",
        ),
        (
            markdown := algorithm("1. $a$") + "See [the line](#line-missing).",
            problem := "to link to an algorithm or a line on the same page",
        ),
    ],
)
def test_that_conversion_fails_when_an_algorithm_or_a_reference_is_invalid(
    markdown: str, problem: str
) -> None:
    with raises(AlgorithmError, match=problem):
        converted(markdown)


def test_that_parsing_fails_when_the_id_does_not_start_with_algorithm(
    parse: AlgorithmParser,
) -> None:
    with raises(AlgorithmError, match="to start with 'algorithm-'"):
        parse.algorithm("mppi", name="A step")


@mark.parametrize(
    ["markdown", "problem"],
    [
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
