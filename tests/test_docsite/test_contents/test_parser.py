from docs.extensions.contents import ContentsParser, TocEntry

from markdown import Markdown
from pytest import mark


def test_that_the_entries_are_read_from_the_table_of_contents() -> None:
    md = Markdown(extensions=["toc"])
    _ = md.convert("# Title\n\n## Section")

    (title,) = ContentsParser(api_class="api-heading").entries(md)
    assert title["html"] == "Title"
    assert [child["html"] for child in title["children"]] == ["Section"]


@mark.parametrize(
    ["entry", "is_api_entry"],
    [
        (
            entry := TocEntry(
                level=2,
                html='<code class="doc-symbol api-heading"></code> Planner',
                children=[],
            ),
            is_api_entry := True,
        ),
        (
            entry := TocEntry(level=2, html="Planners", children=[]),
            is_api_entry := False,
        ),
    ],
)
def test_that_entries_whose_heading_has_the_api_class_are_api_entries(
    entry: TocEntry, is_api_entry: bool
) -> None:
    assert ContentsParser(api_class="api-heading").is_api_entry(entry) is is_api_entry
