from dataclasses import dataclass
from typing import TypedDict

from docs.extensions.html import html


class TocEntry(TypedDict):
    level: int
    html: str
    children: list["TocEntry"]


@dataclass(frozen=True)
class ContentsReader:
    api_class: str
    title_level: int

    def entries(self, entries: list[TocEntry]) -> list[TocEntry]:
        return [
            self._arranged_below_title(entry)
            for entry in self._with_api_entries_as_children_of_sections(entries)
        ]

    def _arranged_below_title(self, entry: TocEntry) -> TocEntry:
        if entry["level"] != self.title_level:
            return entry
        return with_children(
            entry, self._with_api_entries_as_children_of_sections(entry["children"])
        )

    def _with_api_entries_as_children_of_sections(
        self, entries: list[TocEntry]
    ) -> list[TocEntry]:
        arranged: list[TocEntry] = []
        for entry in entries:
            is_api_entry = self._is_api_entry(entry)
            follows_section = len(arranged) > 0 and not self._is_api_entry(arranged[-1])
            if is_api_entry and follows_section:
                section = arranged[-1]
                arranged[-1] = with_children(section, [*section["children"], entry])
            else:
                arranged.append(entry)
        return arranged

    def _is_api_entry(self, entry: TocEntry) -> bool:
        return html.fragment_has_class(entry["html"], self.api_class)


def with_children(entry: TocEntry, children: list[TocEntry]) -> TocEntry:
    copied = entry.copy()
    copied["children"] = children
    return copied
