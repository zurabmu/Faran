from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import html


class HeroBlock(Block):
    """The header of a page: the animated Faran mark above the content of the block,
    centered on the first screen. Links with the class `faran-button` are shown as buttons,
    and `faran-button--primary` marks the main button:

        /// hero

        # Composable Trajectory Planning for Python

        Build trajectory planners from modular components.

        [Get Started](guide/getting-started.md){ .faran-button .faran-button--primary }
        [Examples](guide/examples/index.md){ .faran-button }

        ///
    """

    NAME = "hero"

    def on_create(self, parent: Element) -> Element:
        return element.create(parent)


class HeroExtension(BlocksExtension):
    """Adds the `/// hero` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(HeroBlock, self.getConfigs())


class element:
    @staticmethod
    def create(parent: Element) -> Element:
        hero = html.add_child(
            parent,
            tag="section",
            attributes={"class": "faran-hero", "data-water-strength": "1"},
        )
        mark = html.add_child(
            hero, tag="faran-mark", attributes={"class": "faran-hero__mark"}
        )
        html.set_boolean_attribute(mark, "animate")
        return hero


def makeExtension() -> HeroExtension:
    return HeroExtension()
