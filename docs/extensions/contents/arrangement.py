from typing import Final

from docs.extensions.contents.parser import TocEntry, parse

PAGE_TITLE_LEVEL: Final = 1


class arrange:
    """Functions that arrange the table of contents."""

    @staticmethod
    def entries(entries: list[TocEntry]) -> list[TocEntry]:
        """Returns `entries` arranged as described in the docstring of
        `ContentsExtension`."""
        return [
            arranged_below_title(entry)
            for entry in with_api_entries_as_children_of_sections(entries)
        ]


def arranged_below_title(entry: TocEntry) -> TocEntry:
    if entry["level"] != PAGE_TITLE_LEVEL:
        return entry
    return with_children(
        entry, with_api_entries_as_children_of_sections(entry["children"])
    )


def with_api_entries_as_children_of_sections(
    entries: list[TocEntry],
) -> list[TocEntry]:
    arranged: list[TocEntry] = []
    for entry in entries:
        follows_section = len(arranged) > 0 and not parse.is_api_entry(arranged[-1])
        if parse.is_api_entry(entry) and follows_section:
            section = arranged[-1]
            arranged[-1] = with_children(section, [*section["children"], entry])
        else:
            arranged.append(entry)
    return arranged


def with_children(entry: TocEntry, children: list[TocEntry]) -> TocEntry:
    copied = entry.copy()
    copied["children"] = children
    return copied
