from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.backends.generator import BackendsGenerator
from docs.extensions.backends.parser import BackendsParser
from docs.extensions.html import html

parse: Final = BackendsParser(backends=("NumPy", "JAX"))
generate: Final = BackendsGenerator()


class BackendsBlock(Block):
    """A class of the API reference in each backend, with a tab per backend.

    Write `/// backends` around the `:::` block of the NumPy class followed by the `:::`
    block of the JAX class:

        /// backends

        ::: faran.mppi.savgol.basic.NumPySavGolFilter

        ::: faran.mppi.savgol.accelerated.JaxSavGolFilter

        ///
    """

    NAME = "backends"

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.backends())

    def on_end(self, block: Element) -> None:
        parts = parse.parts(html.children_of(block))
        html.replace_children(block, [generate.part(part) for part in parts])


class BackendsExtension(BlocksExtension):
    """Adds the `/// backends` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(BackendsBlock, self.getConfigs())


def makeExtension() -> BackendsExtension:
    return BackendsExtension()
