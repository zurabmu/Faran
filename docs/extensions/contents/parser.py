from dataclasses import dataclass
from typing import TypedDict, cast

from markdown import Markdown

from docs.extensions.html import html


class TocEntry(TypedDict):
    level: int
    html: str
    children: list["TocEntry"]


@dataclass(frozen=True)
class ContentsParser:
    api_class: str

    def entries(self, md: Markdown) -> list[TocEntry]:
        # Python-Markdown declares no type for the entries that the toc extension stores.
        return cast(list[TocEntry], vars(md)["toc_tokens"])

    def is_api_entry(self, entry: TocEntry) -> bool:
        return html.fragment_has_class(entry["html"], self.api_class)
