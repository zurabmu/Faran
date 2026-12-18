from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import NewElement, html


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
        mark = NewElement(
            "faran-mark", attributes={"class": "faran-hero__mark", "animate": True}
        )
        return html.add(
            parent,
            NewElement(
                "section",
                attributes={"class": "faran-hero", "data-water-strength": "1"},
                children=[mark],
            ),
        )


def makeExtension() -> HeroExtension:
    return HeroExtension()
