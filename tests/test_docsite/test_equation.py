from docs.extensions import EquationError, EquationExtension
from docs.extensions.equation import EquationConfig, EquationParser

from markdown import Markdown
from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def parse() -> EquationParser:
    return EquationParser(EquationConfig(tag="test-equation", id_prefix="equation-"))


def test_that_references_to_equations_are_numbered_in_page_order() -> None:
    html = Markdown(
        extensions=[EquationExtension(), "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    ).convert(
        "/// equation | equation-first\n\n$$\nx = y\n$$\n\n///\n\n"
        "/// equation | equation-second\n\n$$\ny = z\n$$\n\n///\n\n"
        "See [](#equation-second)."
    )

    assert docsite.links_of(docsite.page(html)) == {"#equation-second": "(2)"}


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
