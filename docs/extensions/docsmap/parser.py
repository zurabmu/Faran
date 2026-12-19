from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html


class DocsMapError(Exception):
    """Raised when a docs map block does not contain exactly one list of destinations."""


@dataclass(frozen=True)
class DocsMap:
    """The content of a docs map block."""

    destinations: Element
    below_map: tuple[Element, ...]


class parse:
    """Functions that read docs map blocks."""

    @staticmethod
    def docs_map(block: Element) -> DocsMap:
        """Raises `DocsMapError` unless `block` contains exactly one bulleted list."""
        destinations = destinations_of(block)
        below_map = tuple(
            child for child in html.children_of(block) if child is not destinations
        )
        return DocsMap(destinations=destinations, below_map=below_map)


def destinations_of(block: Element) -> Element:
    lists = html.bulleted_lists_in(block)
    if len(lists) != 1:
        raise DocsMapError(
            "Expected a docs map block to contain exactly one list of destinations, "
            f"but the block contains {len(lists)}."
        )
    (destinations,) = lists
    return destinations
