from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block, type_string

from docs.extensions.html import html

VARIANTS: Final = "faran-variants"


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

    def on_create(self, parent: Element) -> Element:
        return element.create_variants(parent, label=self.argument)

    def on_end(self, block: Element) -> None:
        if not html.has_children(block):
            raise VariantsError(
                f"Expected the variants block '{self.argument}' to contain at least one "
                "'variant' block, but the variants block contains none."
            )


class VariantBlock(Block):
    """One variant inside a variants block.

    Write `//// variant | <name>` inside a variants block, described in `VariantsBlock`.
    The option `note` is a short description shown with the name.
    """

    NAME = "variant"
    ARGUMENT = True
    OPTIONS = {"note": ("", type_string)}

    def on_create(self, parent: Element) -> Element:
        if not element.is_variants(parent):
            raise VariantsError(
                f"Expected the variant '{self.argument}' to be inside a variants block, "
                f"but the variant is inside <{html.tag_of(parent)}>."
            )
        return element.add_variant(
            parent, name=self.argument, note=self.options["note"]
        )


class VariantsExtension(BlocksExtension):
    """Adds the `/// variants` and `/// variant` blocks."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(VariantsBlock, self.getConfigs())
        block_mgr.register(VariantBlock, self.getConfigs())


class element:
    @staticmethod
    def create_variants(parent: Element, *, label: str) -> Element:
        return html.add_child(parent, tag=VARIANTS, attributes={"label": label})

    @staticmethod
    def is_variants(candidate: Element) -> bool:
        return html.tag_of(candidate) == VARIANTS

    @staticmethod
    def add_variant(variants: Element, *, name: str, note: str) -> Element:
        index = len(html.children_of(variants))
        variant = html.add_child(variants, tag="div")
        html.place_in_slot(variant, f"variant-{index}")
        html.set_attribute(variant, "data-name", name)
        html.set_attribute(variant, "data-note", note)
        return variant


def makeExtension() -> VariantsExtension:
    return VariantsExtension()
