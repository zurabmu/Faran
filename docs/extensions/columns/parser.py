from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html


class ColumnsError(Exception):
    """Raised when a columns block does not have exactly one `---` line."""


@dataclass(frozen=True)
class Columns:
    """The children of a columns block on each side of the separator."""

    left: tuple[Element, ...]
    right: tuple[Element, ...]


class parse:
    """Functions that read columns blocks."""

    @staticmethod
    def columns(children: list[Element]) -> Columns:
        """Raises `ColumnsError` unless `children` contain exactly one thematic
        break."""
        separator = separator_index(children)
        return Columns(
            left=tuple(children[:separator]), right=tuple(children[separator + 1 :])
        )


def separator_index(children: list[Element]) -> int:
    separators = [
        index for index, child in enumerate(children) if html.is_thematic_break(child)
    ]
    if len(separators) != 1:
        raise ColumnsError(
            "Expected a columns block to have exactly one '---' line between the "
            f"columns, but the block has {len(separators)}."
        )
    (separator,) = separators
    return separator
