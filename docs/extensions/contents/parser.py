from dataclasses import dataclass
from typing import TypedDict, cast

from markdown import Markdown

from docs.extensions.html import html


class TocEntry(TypedDict):
    """An entry of the table of contents, as the toc extension of Python-Markdown stores
    the entry."""

    level: int
    html: str
    children: list["TocEntry"]


@dataclass(frozen=True)
class ContentsParser:
    """Reads the table of contents. The heading of each object of the API reference
    contains an element with the class `api_class`."""

    api_class: str

    def entries(self, md: Markdown) -> list[TocEntry]:
        """Returns the entries that the toc extension stored in `md`."""
        # Python-Markdown declares no type for the entries that the toc extension stores.
        return cast(list[TocEntry], vars(md)["toc_tokens"])

    def is_api_entry(self, entry: TocEntry) -> bool:
        """Returns whether `entry` is the entry of an object of the API reference."""
        return html.fragment_has_class(entry["html"], self.api_class)
