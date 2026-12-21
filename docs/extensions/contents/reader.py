from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypedDict

from docs.extensions.html import html


class TocToken(TypedDict):
    level: int
    id: str
    html: str
    children: list["TocToken"]


@dataclass(frozen=True)
class ContentsEntry:
    id: str
    level: int
    is_api: bool
    children: tuple["ContentsEntry", ...] = ()


@dataclass(frozen=True)
class ContentsReader:
    api_class: str
    title_level: int

    def entries(self, tokens: Sequence[TocToken]) -> tuple[ContentsEntry, ...]:
        entries = self._entries_of(tokens)
        return tuple(
            self._arranged_below_title(entry)
            for entry in with_api_entries_under_sections(entries)
        )

    def _entries_of(self, tokens: Sequence[TocToken]) -> tuple[ContentsEntry, ...]:
        return tuple(self._entry_of(token) for token in tokens)

    def _entry_of(self, token: TocToken) -> ContentsEntry:
        return ContentsEntry(
            id=token["id"],
            level=token["level"],
            is_api=html.fragment_has_class(token["html"], self.api_class),
            children=self._entries_of(token["children"]),
        )

    def _arranged_below_title(self, entry: ContentsEntry) -> ContentsEntry:
        if entry.level != self.title_level:
            return entry
        return replace(entry, children=with_api_entries_under_sections(entry.children))


def with_api_entries_under_sections(
    entries: Sequence[ContentsEntry],
) -> tuple[ContentsEntry, ...]:
    arranged: list[ContentsEntry] = []
    for entry in entries:
        follows_section = len(arranged) > 0 and not arranged[-1].is_api
        if entry.is_api and follows_section:
            section = arranged[-1]
            arranged[-1] = replace(section, children=(*section.children, entry))
        else:
            arranged.append(entry)
    return tuple(arranged)
