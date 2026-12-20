from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.columns.generator import ColumnsGenerator
from docs.extensions.columns.parser import ColumnsParser
from docs.extensions.html import html

parse: Final = ColumnsParser()
generate: Final = ColumnsGenerator()


class ColumnsBlock(Block):
    """Two columns side by side, which stack on narrow screens.

    Written as a `/// columns` block. A `---` line inside the block separates the left
    column from the right column.
    """

    NAME = "columns"

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.columns())

    def on_end(self, block: Element) -> None:
        columns = parse.columns(html.children_of(block))
        html.replace_children(block, generate.parts(columns))


class ColumnsExtension(BlocksExtension):
    """Adds the `/// columns` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(ColumnsBlock, self.getConfigs())


def makeExtension() -> ColumnsExtension:
    return ColumnsExtension()
