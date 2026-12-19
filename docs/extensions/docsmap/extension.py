from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.docsmap.generator import generate
from docs.extensions.docsmap.parser import parse
from docs.extensions.html import html


class DocsMapBlock(Block):
    """A map of the documentation that a planner drives through.

    Write `/// docs-map` around a list in which each item contains a link followed by a
    colon and a description. Any other content of the block is shown below the map:

        /// docs-map

        - [Getting Started](guide/getting-started.md): Install Faran and run a planner.
        - [API Reference](api/index.md): Detailed usage instructions.

        Point at a section to see the planner find a path to it.

        ///
    """

    NAME = "docs-map"

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.block())

    def on_end(self, block: Element) -> None:
        docs_map = parse.docs_map(block)
        html.replace_children(
            block, [generate.docs_map(docs_map.destinations), *docs_map.below_map]
        )


class DocsMapExtension(BlocksExtension):
    """Adds the `/// docs-map` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(DocsMapBlock, self.getConfigs())


def makeExtension() -> DocsMapExtension:
    return DocsMapExtension()
