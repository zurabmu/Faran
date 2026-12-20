from typing import Final
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor

from docs.extensions.block import TypedBlock
from docs.extensions.html import html
from docs.extensions.variants.config import VariantsConfig
from docs.extensions.variants.generator import VariantsGenerator
from docs.extensions.variants.parser import VariantsParser

CONFIG: Final = VariantsConfig(tag="faran-variants")
parse: Final = VariantsParser(CONFIG)
generate: Final = VariantsGenerator(CONFIG)


class VariantOptions(msgspec.Struct, frozen=True):
    note: str = ""


class VariantsBlock(TypedBlock):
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

    def on_markdown(self) -> str:
        return "block"

    @property
    def label(self) -> str:
        return self.argument

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.variants(label=self.label))

    def on_end(self, block: Element) -> None:
        parse.verify_has_variants(block, label=self.label)


class VariantBlock(TypedBlock[VariantOptions]):
    """One variant inside a variants block.

    Write `//// variant | <name>` inside a variants block, described in `VariantsBlock`.
    The option `note` is a short description shown with the name.
    """

    NAME = "variant"

    @property
    def name(self) -> str:
        return self.argument

    def on_create(self, parent: Element) -> Element:
        parse.verify_inside_variants(parent, variant=self.name)
        variant = generate.variant(
            index=parse.variant_count(parent),
            name=self.name,
            note=self.typed_options.note,
        )
        return html.add(parent, variant)


class VariantsExtension(BlocksExtension):
    """Adds the `/// variants` and `/// variant` blocks."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(VariantsBlock, self.getConfigs())
        block_mgr.register(VariantBlock, self.getConfigs())


def makeExtension() -> VariantsExtension:
    return VariantsExtension()
