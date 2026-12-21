from docs.extensions.contents import ContentsReader, TocEntry


def arranged(entries: list[TocEntry]) -> list[TocEntry]:
    return ContentsReader(api_class="api-heading", title_level=1).entries(entries)


def section(name: str) -> TocEntry:
    return TocEntry(level=2, html=name, children=[])


def api(name: str) -> TocEntry:
    return TocEntry(
        level=2,
        html=f'<code class="doc-symbol api-heading"></code> {name}',
        children=[],
    )


def outline(entries: list[TocEntry]) -> list[tuple[str, list[str]]]:
    return [
        (entry["html"], [child["html"] for child in entry["children"]])
        for entry in entries
    ]


def test_that_api_entries_are_children_of_the_preceding_section() -> None:
    entries = [section("Planners"), api("MPPI"), api("iLQR"), section("Costs")]

    assert outline(arranged(entries)) == [
        ("Planners", [api("MPPI")["html"], api("iLQR")["html"]]),
        ("Costs", []),
    ]


def test_that_api_entries_before_the_first_section_stay_at_the_same_level() -> None:
    entries = [api("MPPI"), section("Planners")]

    assert outline(arranged(entries)) == [
        (api("MPPI")["html"], []),
        ("Planners", []),
    ]


def test_that_api_entries_below_the_page_title_are_arranged_too() -> None:
    title = TocEntry(
        level=1, html="Planning", children=[section("Planners"), api("MPPI")]
    )

    (arranged_title,) = arranged([title])
    assert outline(arranged_title["children"]) == [("Planners", [api("MPPI")["html"]])]
