from collections.abc import Collection
from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.header import header
from docs.extensions.html import Attributes, Child, NewElement, Slotted, html
from docs.extensions.numbering import numbering

ELEMENT: Final = "faran-equation"
REFERENCE_PREFIX: Final = "#equation-"


class EquationError(Exception):
    """Raised when an equation block or a reference to an equation is invalid."""


class EquationBlock(Block):
    """An equation followed by the definitions of the symbols of the equation.

    Write `/// equation | <ID>` around one display formula and a list of the symbols.
    The ID starts with `equation-`. Each list item starts with a symbol as inline math,
    followed by a description of the symbol:

        /// equation | equation-mpc

        $$
        x_{t+1} = f(x_t, u_t)
        $$

        - $f$ is the dynamics model.
        - $u_t$ is the control input at step $t$.

        ///

    The equations on a page are numbered in page order. An empty link to the ID of an
    equation, such as `equation [](#equation-mpc)`, gets the number of the equation as
    the text of the link. Equations can be referred to only from the page of the
    equation.
    """

    NAME = "equation"
    ARGUMENT = True

    def on_markdown(self) -> str:
        return "block"

    @property
    def equation(self) -> str:
        return header.argument_of(self)

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, element.equation(equation=self.equation))

    def on_end(self, block: Element) -> None:
        verify_one_formula(block, equation=self.equation)
        html.replace_children(
            block, [element.part(child) for child in html.children_of(block)]
        )

    def on_inline_end(self, block: Element) -> None:
        for item in element.symbols_of(block):
            verify_starts_with_symbol(item, equation=self.equation)


class EquationNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_equations(root)
        numbering.write_references(
            root,
            targets=targets.all_in(root),
            linked_by=targets.linked_by,
            missing=missing_target,
        )


class EquationExtension(BlocksExtension):
    """Adds the `/// equation` block, described in `EquationBlock`."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(EquationBlock, self.getConfigs())
        md.treeprocessors.register(EquationNumbers(md), "equation_numbers", 19)


def verify_one_formula(block: Element, *, equation: str) -> None:
    formulas = [child for child in html.children_of(block) if html.is_math(child)]
    if len(formulas) != 1:
        raise EquationError(
            f"Expected the equation '{equation}' to contain one display formula, but "
            f"the equation contains {len(formulas)}."
        )


def verify_starts_with_symbol(item: Element, *, equation: str) -> None:
    if not html.starts_with_math(item):
        raise EquationError(
            f"Expected every item in the symbol list of the equation '{equation}' to "
            f"start with inline math, but one starts with '{html.text_of(item)[:40]}'."
        )


class element:
    @staticmethod
    def equation(*, equation: str) -> NewElement:
        return NewElement(ELEMENT, attributes={"id": equation})

    @staticmethod
    def part(child: Element) -> Child:
        if html.is_math(child):
            return Slotted(child, slot="formula")
        if html.is_bulleted_list(child):
            return Slotted(child, slot="symbols")
        return child

    @staticmethod
    def numbered(number: int) -> Attributes:
        return {"number": f"({number})"}

    @staticmethod
    def symbols_of(equation: Element) -> list[Element]:
        return [
            item
            for symbol_list in html.children_in_slot(equation, "symbols")
            for item in html.items_of(symbol_list)
        ]

    @staticmethod
    def equations_in(root: Element) -> list[Element]:
        return html.find_all(root, tag=ELEMENT)


class targets:
    @staticmethod
    def all_in(root: Element) -> list[Element]:
        return element.equations_in(root)

    @staticmethod
    def linked_by(href: str) -> bool:
        return REFERENCE_PREFIX in href


def number_equations(root: Element) -> None:
    for number, equation in enumerate(element.equations_in(root), start=1):
        html.set_attributes(equation, element.numbered(number))


def missing_target(href: str, available: Collection[str]) -> EquationError:
    return EquationError(
        f"Expected the equation reference '{href}' to link to an equation on the "
        f"same page, but the page has only {', '.join(available) or 'no equations'}."
    )


def makeExtension() -> EquationExtension:
    return EquationExtension()
