from docs.extensions import ColumnsError, ColumnsReader

from pytest import mark, raises
from tests.test_docsite.dsl import docsite


def test_that_the_columns_are_split_at_the_separator() -> None:
    left, also_left, separator, right = docsite.content(
        "Left.\n\nAlso left.\n\n---\n\nRight."
    )

    columns = ColumnsReader().columns([left, also_left, separator, right])

    assert columns.left == (left, also_left)
    assert columns.right == (right,)


@mark.parametrize(
    "markdown",
    [
        markdown := "Left.\n\nRight.",
        markdown := "Left.\n\n---\n\nMiddle.\n\n---\n\nRight.",
    ],
)
def test_that_reading_fails_without_exactly_one_separator(markdown: str) -> None:
    with raises(ColumnsError, match="exactly one '---' line"):
        ColumnsReader().columns(list(docsite.content(markdown)))
