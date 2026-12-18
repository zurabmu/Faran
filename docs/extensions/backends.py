from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import html

BACKENDS = ("NumPy", "JAX")


class BackendsError(Exception):
    """Raised when a backends block does not contain one part for each backend."""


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
        return element.create(parent)

    def on_end(self, block: Element) -> None:
        parts = html.children_of(block)
        if len(parts) != len(BACKENDS):
            raise BackendsError(
                "Expected a backends block to contain one part for each of "
                f"{', '.join(BACKENDS)}, but the block contains {len(parts)} parts."
            )
        for backend, part in zip(BACKENDS, parts, strict=True):
            element.place_in_slot(block, part=part, backend=backend)


class BackendsExtension(BlocksExtension):
    """Adds the `/// backends` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(BackendsBlock, self.getConfigs())


class element:
    @staticmethod
    def create(parent: Element) -> Element:
        return html.add_child(parent, tag="faran-backends")

    @staticmethod
    def place_in_slot(backends: Element, *, part: Element, backend: str) -> None:
        wrapper = html.wrap(backends, part, tag="div")
        html.place_in_slot(wrapper, backend)


def makeExtension() -> BackendsExtension:
    return BackendsExtension()
