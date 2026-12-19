from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import NewElement, html


class DocsMapError(Exception):
    """Raised when a docs map block does not contain exactly one list of destinations."""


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
        return html.add(parent, element.block())

    def on_end(self, block: Element) -> None:
        destinations = destinations_of(block)
        below_map = [
            child for child in html.children_of(block) if child is not destinations
        ]
        html.replace_children(block, [element.docs_map(destinations), *below_map])


class DocsMapExtension(BlocksExtension):
    """Adds the `/// docs-map` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(DocsMapBlock, self.getConfigs())


def destinations_of(block: Element) -> Element:
    lists = html.bulleted_lists_in(block)
    if len(lists) != 1:
        raise DocsMapError(
            "Expected a docs map block to contain exactly one list of destinations, "
            f"but the block contains {len(lists)}."
        )
    (destinations,) = lists
    return destinations


class element:
    @staticmethod
    def block() -> NewElement:
        return NewElement("div", attributes={"class": "faran-docs-map"})

    @staticmethod
    def docs_map(destinations: Element) -> NewElement:
        return NewElement("faran-docs-map", children=[destinations])


def makeExtension() -> DocsMapExtension:
    return DocsMapExtension()
