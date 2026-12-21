from docs.extensions import ContentsEntry, ContentsReader, TocToken

from pytest import fixture


@fixture
def read() -> ContentsReader:
    return ContentsReader(api_class="api-heading", title_level=1)


def section(id: str, *children: TocToken, level: int = 2) -> TocToken:
    return TocToken(level=level, id=id, html=id, children=list(children))


def api(id: str) -> TocToken:
    heading = f'<code class="doc-symbol api-heading"></code> {id}'
    return TocToken(level=2, id=id, html=heading, children=[])


def section_entry(id: str, *children: ContentsEntry, level: int = 2) -> ContentsEntry:
    return ContentsEntry(id=id, level=level, is_api=False, children=children)


def api_entry(id: str) -> ContentsEntry:
    return ContentsEntry(id=id, level=2, is_api=True)


def test_that_api_entries_are_children_of_the_preceding_section(
    read: ContentsReader,
) -> None:
    entries = read.entries(
        [section("planners"), api("mppi"), api("ilqr"), section("costs")]
    )

    assert entries == (
        section_entry("planners", api_entry("mppi"), api_entry("ilqr")),
        section_entry("costs"),
    )


def test_that_api_entries_before_the_first_section_stay_at_the_same_level(
    read: ContentsReader,
) -> None:
    entries = read.entries([api("mppi"), section("planners")])

    assert entries == (api_entry("mppi"), section_entry("planners"))


def test_that_api_entries_below_the_page_title_are_arranged_too(
    read: ContentsReader,
) -> None:
    entries = read.entries(
        [section("planning", section("planners"), api("mppi"), level=1)]
    )

    assert entries == (
        section_entry(
            "planning", section_entry("planners", api_entry("mppi")), level=1
        ),
    )
