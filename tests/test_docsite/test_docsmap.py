from docs.extensions import DocsMapError, DocsMapReader

from pytest import mark, raises
from tests.test_docsite.dsl import docsite


def test_that_the_list_is_the_destinations_and_the_rest_is_below_the_map() -> None:
    block = docsite.content("Above.\n\n- [Guide](guide.md): Start here.\n\nBelow.")
    above, destinations, below = block

    docs_map = DocsMapReader().docs_map(block)

    assert docs_map.destinations is destinations
    assert docs_map.below_map == (above, below)


@mark.parametrize(
    "markdown",
    [
        markdown := "No destinations.",
        markdown := "- [Guide](guide.md): Start.\n\nText.\n\n- [API](api.md): Look up.",
    ],
)
def test_that_reading_fails_without_exactly_one_list_of_destinations(
    markdown: str,
) -> None:
    with raises(DocsMapError, match="exactly one list of destinations"):
        DocsMapReader().docs_map(docsite.content(markdown))
