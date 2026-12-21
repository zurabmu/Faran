from docs.extensions import ContentsEntry, ContentsReader

from pytest import fixture


@fixture
def read() -> ContentsReader:
    return ContentsReader(api_class="api-heading", title_level=1)


def section(id: str, *children: ContentsEntry) -> ContentsEntry:
    return ContentsEntry(id=id, level=2, is_api=False, children=children)


def api(id: str) -> ContentsEntry:
    return ContentsEntry(id=id, level=2, is_api=True)


def test_that_api_entries_are_children_of_the_preceding_section(
    read: ContentsReader,
) -> None:
    arranged = read.arranged(
        [section("planners"), api("mppi"), api("ilqr"), section("costs")]
    )

    assert arranged == (section("planners", api("mppi"), api("ilqr")), section("costs"))


def test_that_api_entries_before_the_first_section_stay_at_the_same_level(
    read: ContentsReader,
) -> None:
    arranged = read.arranged([api("mppi"), section("planners")])

    assert arranged == (api("mppi"), section("planners"))


def test_that_api_entries_below_the_page_title_are_arranged_too(
    read: ContentsReader,
) -> None:
    title = ContentsEntry(
        id="planning",
        level=1,
        is_api=False,
        children=(section("planners"), api("mppi")),
    )

    assert read.arranged([title]) == (
        ContentsEntry(
            id="planning",
            level=1,
            is_api=False,
            children=(section("planners", api("mppi")),),
        ),
    )
