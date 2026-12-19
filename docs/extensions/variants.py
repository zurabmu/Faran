from typing import Final
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.header import header
from docs.extensions.html import NewElement, html

VARIANTS: Final = "faran-variants"


class VariantOptions(msgspec.Struct, frozen=True):
    note: str = ""


class VariantsError(Exception):
    """Raised when a variants block contains no variant, or a variant is outside a variants block."""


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
        return html.add(parent, element.variants(label=self.label))

    def on_end(self, block: Element) -> None:
        if not html.has_children(block):
            raise VariantsError(
                f"Expected the variants block '{self.label}' to contain at least one "
                "'variant' block, but the variants block contains none."
            )


class VariantBlock(Block):
    """One variant inside a variants block.

    Write `//// variant | <name>` inside a variants block, described in `VariantsBlock`.
    The option `note` is a short description shown with the name.
    """

    NAME = "variant"
    ARGUMENT = True
    OPTIONS = header.options_spec(VariantOptions)

    @property
    def name(self) -> str:
        return header.argument_of(self)

    def on_create(self, parent: Element) -> Element:
        if not element.is_variants(parent):
            raise VariantsError(
                f"Expected the variant '{self.name}' to be inside a variants block, "
                f"but the variant is inside <{html.tag_of(parent)}>."
            )
        variant = element.variant(
            index=len(html.children_of(parent)),
            name=self.name,
            note=header.options_of(self, VariantOptions).note,
        )
        return html.add(parent, variant)


class VariantsExtension(BlocksExtension):
    """Adds the `/// variants` and `/// variant` blocks."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(VariantsBlock, self.getConfigs())
        block_mgr.register(VariantBlock, self.getConfigs())


class element:
    @staticmethod
    def variants(*, label: str) -> NewElement:
        return NewElement(VARIANTS, attributes={"label": label})

    @staticmethod
    def is_variants(candidate: Element) -> bool:
        return html.tag_of(candidate) == VARIANTS

    @staticmethod
    def variant(*, index: int, name: str, note: str) -> NewElement:
        return NewElement(
            "div",
            slot=f"variant-{index}",
            attributes={"data-name": name, "data-note": note},
        )


def makeExtension() -> VariantsExtension:
    return VariantsExtension()
