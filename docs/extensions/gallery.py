from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import NewElement, html

HEADING_LEVELS = (2, 3, 4)


class GalleryError(Exception):
    """Raised when a gallery block does not start with a heading."""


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
        return html.add(parent, element.gallery())

    def on_end(self, block: Element) -> None:
        children = html.children_of(block)
        ensure_first_is_heading(children)
        html.replace_children(
            block,
            [
                element.section(index=index, contents=contents)
                for index, contents in enumerate(sections_of(children))
            ],
        )


class GalleryExtension(BlocksExtension):
    """Adds the `/// gallery` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(GalleryBlock, self.getConfigs())


def ensure_first_is_heading(children: list[Element]) -> None:
    starts_with_heading = len(children) > 0 and is_heading(children[0])
    if not starts_with_heading:
        raise GalleryError(
            "Expected a gallery block to start with a heading that names the first "
            "section of the gallery, but the block does not."
        )


def is_heading(child: Element) -> bool:
    return html.is_heading(child, levels=HEADING_LEVELS)


def sections_of(children: list[Element]) -> list[list[Element]]:
    sections: list[list[Element]] = []
    for child in children:
        if is_heading(child):
            sections.append([])
        sections[-1].append(child)
    return sections


class element:
    @staticmethod
    def gallery() -> NewElement:
        return NewElement(
            "faran-gallery", attributes={"data-water-ignores-presses": True}
        )

    @staticmethod
    def section(*, index: int, contents: list[Element]) -> NewElement:
        return NewElement("section", slot=f"panel-{index}", children=contents)


def makeExtension() -> GalleryExtension:
    return GalleryExtension()
