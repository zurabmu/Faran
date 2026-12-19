from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.gallery.generator import generate
from docs.extensions.gallery.parser import parse
from docs.extensions.html import html


class GalleryBlock(Block):
    """A gallery that shows one section at a time and switches sections automatically.

    Write `/// gallery` around sections that each start with a heading. The text of the
    heading is the name of the tab of the section:

        /// gallery

        ### Composable

        Text and code of the first section.

        ### Tested

        Text and code of the second section.

        ///
    """

    NAME = "gallery"

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.gallery())

    def on_end(self, block: Element) -> None:
        sections = parse.sections(html.children_of(block))
        html.replace_children(block, generate.sections(sections))


class GalleryExtension(BlocksExtension):
    """Adds the `/// gallery` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(GalleryBlock, self.getConfigs())


def makeExtension() -> GalleryExtension:
    return GalleryExtension()
