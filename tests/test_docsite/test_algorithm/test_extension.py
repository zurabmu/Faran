from textwrap import indent
from xml.etree.ElementTree import Element, fromstring

from docs.extensions import AlgorithmError, AlgorithmExtension

from markdown import Markdown
from pytest import mark, raises
from tests.test_docsite.dsl import docsite


def algorithm(
    lines: str, *, id: str = "algorithm-a", name: str = "A step", **lists: str
) -> str:
    content = docsite.algorithm_content(lines, **lists)
    options = indent(f"name: {name}\n", "    ") if name else ""
    return f"/// algorithm | {id}\n{options}\n{content}\n\n///\n\n"


def converted(markdown: str) -> Element:
    html = Markdown(
        extensions=[AlgorithmExtension(), "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    ).convert(markdown)
    return fromstring(f"<page>{html}</page>")


def steps_of(page: Element) -> list[str]:
    return [
        item.get("number", "stage")
        for item in page.iter("li")
        if item.get("number") is not None or item.get("stage") is not None
    ]


def links_of(page: Element) -> dict[str, str]:
    return {link.get("href", ""): link.text or "" for link in page.iter("a")}


def texts_in(page: Element, *, slot: str) -> list[str]:
    items = required(page.find(f".//ul[@slot='{slot}']")).iter("li")
    return [(item[0].tail or "").strip() for item in items]


def required(element: Element | None) -> Element:
    assert element is not None
    return element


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

    assert links_of(page) == {"#line-return": "2", "#algorithm-second": "2"}


def test_that_the_text_of_a_link_to_a_line_is_kept_when_the_link_has_text() -> None:
    page = converted(algorithm("1. $a$ {#line-a}") + "See [the first line](#line-a).")

    assert links_of(page) == {"#line-a": "the first line"}


def test_that_inputs_and_outputs_are_in_separate_slots() -> None:
    page = converted(
        algorithm(
            "1. **return** $x$",
            inputs="- $t$ is the time.\n- $s$ is the state.",
            outputs="- $x$ is the result.",
        )
    )

    assert texts_in(page, slot="inputs") == ["is the time.", "is the state."]
    assert texts_in(page, slot="outputs") == ["is the result."]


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
