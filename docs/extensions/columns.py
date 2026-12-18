from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import NewElement, html


class ColumnsError(Exception):
    """Raised when a columns block does not have exactly one `---` line."""


class ColumnsBlock(Block):
    """Two columns side by side, which stack on narrow screens.

    Written as a `/// columns` block. A `---` line inside the block separates the left
    column from the right column.
    """

    NAME = "columns"

    def on_create(self, parent: Element) -> Element:
        return element.create(parent)

    def on_end(self, block: Element) -> None:
        left, right = split_at_separator(html.detach_children(block))
        element.add_column(block, side="left", contents=left)
        element.add_column(block, side="right", contents=right)


class ColumnsExtension(BlocksExtension):
    """Adds the `/// columns` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(ColumnsBlock, self.getConfigs())


def split_at_separator(
    children: list[Element],
) -> tuple[list[Element], list[Element]]:
    separator = separator_index(children)
    return children[:separator], children[separator + 1 :]


def separator_index(children: list[Element]) -> int:
    separators = [index for index, child in enumerate(children) if is_separator(child)]
    if len(separators) != 1:
        raise ColumnsError(
            "Expected a columns block to have exactly one '---' line between the "
            f"columns, but the block has {len(separators)}."
        )
    (separator,) = separators
    return separator


def is_separator(child: Element) -> bool:
    return html.is_thematic_break(child)


class element:
    @staticmethod
    def create(parent: Element) -> Element:
        return html.add(
            parent, NewElement("div", attributes={"class": "faran-columns"})
        )

    @staticmethod
    def add_column(columns: Element, *, side: str, contents: list[Element]) -> None:
        html.add(
            columns,
            NewElement(
                "div", attributes={"class": f"faran-columns__{side}"}, children=contents
            ),
        )


def makeExtension() -> ColumnsExtension:
    return ColumnsExtension()
