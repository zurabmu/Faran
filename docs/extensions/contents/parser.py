from typing import Final, TypedDict, cast

from markdown import Markdown

from docs.extensions.html import html

API_SYMBOL: Final = "doc-symbol-heading"


class TocEntry(TypedDict):
    """An entry of the table of contents, as the toc extension of Python-Markdown stores
    the entry."""

    level: int
    html: str
    children: list["TocEntry"]


class parse:
    """Functions that read the table of contents."""

    @staticmethod
    def entries(md: Markdown) -> list[TocEntry]:
        """Returns the entries that the toc extension stored in `md`."""
        # Python-Markdown declares no type for the entries that the toc extension stores.
        return cast(list[TocEntry], vars(md)["toc_tokens"])

    @staticmethod
    def is_api_entry(entry: TocEntry) -> bool:
        """Returns whether `entry` is the entry of an object of the API reference."""
        return html.fragment_has_class(entry["html"], API_SYMBOL)
