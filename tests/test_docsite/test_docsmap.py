from docs.extensions.docsmap import DocsMapError, DocsMapParser

from pytest import mark, raises
from tests.test_docsite.dsl import docsite


def test_that_the_list_is_the_destinations_and_the_rest_is_below_the_map() -> None:
    docs_map = DocsMapParser().docs_map(
        docsite.content("Above.\n\n- [Guide](guide.md): Start here.\n\nBelow.")
    )

    assert docsite.texts_of([docs_map.destinations]) == ["Guide: Start here."]
    assert docsite.texts_of(docs_map.below_map) == ["Above.", "Below."]


@mark.parametrize(
    "markdown",
    [
        markdown := "No destinations.",
        markdown := "- [Guide](guide.md): Start.\n\nText.\n\n- [API](api.md): Look up.",
    ],
)
def test_that_parsing_fails_without_exactly_one_list_of_destinations(
    markdown: str,
) -> None:
    with raises(DocsMapError, match="exactly one list of destinations"):
        DocsMapParser().docs_map(docsite.content(markdown))
