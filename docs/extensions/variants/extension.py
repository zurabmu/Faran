from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.header import header
from docs.extensions.html import html
from docs.extensions.variants.generator import generate
from docs.extensions.variants.parser import parse


class VariantOptions(msgspec.Struct, frozen=True):
    note: str = ""


class VariantsBlock(Block):
    """Content that exists in several variants, of which the reader sees one at a time.

    Write `/// variants | <label>` around one `//// variant | <name>` block per variant.
    The label names the choice between the variants. Variants blocks with the same label
    on a page show the same variant:

        /// variants | Backend

        //// variant | NumPy
            note: Prototyping and debugging

        Content shown for NumPy.

        ////

        //// variant | JAX

        Content shown for JAX.

        ////

        ///
    """

    NAME = "variants"
    ARGUMENT = True

    def on_markdown(self) -> str:
        return "block"

    @property
    def label(self) -> str:
        return header.argument_of(self)

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.variants(label=self.label))

    def on_end(self, block: Element) -> None:
        parse.verify_has_variants(block, label=self.label)


class VariantBlock(Block):
    """One variant inside a variants block.

    Write `//// variant | <name>` inside a variants block, described in `VariantsBlock`.
    The option `note` is a short description shown with the name.
    """

    NAME = "variant"
    ARGUMENT = True
    OPTIONS = header.declared_options(VariantOptions)

    @property
    def name(self) -> str:
        return header.argument_of(self)

    def on_create(self, parent: Element) -> Element:
        parse.verify_inside_variants(parent, variant=self.name)
        variant = generate.variant(
            index=parse.variant_count(parent),
            name=self.name,
            note=header.options_of(self, VariantOptions).note,
        )
        return html.add(parent, variant)


class VariantsExtension(BlocksExtension):
    """Adds the `/// variants` and `/// variant` blocks."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(VariantsBlock, self.getConfigs())
        block_mgr.register(VariantBlock, self.getConfigs())


def makeExtension() -> VariantsExtension:
    return VariantsExtension()
