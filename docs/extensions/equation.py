from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import html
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

    def on_create(self, parent: Element) -> Element:
        return component.create(parent, equation=self.argument)

    def on_end(self, block: Element) -> None:
        component.place_in_slots(
            formula=formula_of(block), symbols=html.bulleted_lists_in(block)
        )

    def on_inline_end(self, block: Element) -> None:
        for item in component.symbols_of(block):
            verify_starts_with_symbol(item, equation=self.argument)


class EquationNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_equations(root)
        labels = numbering.labels_of(targets.all_in(root))
        for link in html.links_in(root):
            if targets.linked_by(html.attribute(link, "href")):
                write_reference(link, labels)


class EquationExtension(BlocksExtension):
    """Adds the `/// equation` block, described in `EquationBlock`."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(EquationBlock, self.getConfigs())
        md.treeprocessors.register(EquationNumbers(md), "equation_numbers", 19)


def formula_of(equation: Element) -> Element:
    formulas = [child for child in html.children_of(equation) if html.is_math(child)]
    if len(formulas) != 1:
        raise EquationError(
            f"Expected the equation '{html.attribute(equation, 'id')}' to contain one "
            f"display formula, but the equation contains {len(formulas)}."
        )
    (formula,) = formulas
    return formula


def verify_starts_with_symbol(item: Element, *, equation: str) -> None:
    if not html.starts_with_math(item):
        raise EquationError(
            f"Expected every item in the symbol list of the equation '{equation}' to "
            f"start with inline math, but one starts with '{html.text_of(item)[:40]}'."
        )


class component:
    @staticmethod
    def create(parent: Element, *, equation: str) -> Element:
        return html.add_child(parent, tag=ELEMENT, attributes={"id": equation})

    @staticmethod
    def place_in_slots(*, formula: Element, symbols: list[Element]) -> None:
        html.place_in_slot(formula, "formula")
        for symbol_list in symbols:
            html.place_in_slot(symbol_list, "symbols")

    @staticmethod
    def symbols_of(equation: Element) -> list[Element]:
        return [
            item
            for symbol_list in html.children_in_slot(equation, "symbols")
            for item in html.items_of(symbol_list)
        ]

    @staticmethod
    def set_number(equation: Element, number: int) -> None:
        html.set_attribute(equation, "number", f"({number})")

    @staticmethod
    def equations_in(root: Element) -> list[Element]:
        return html.find_all(root, tag=ELEMENT)


class targets:
    @staticmethod
    def all_in(root: Element) -> list[Element]:
        return component.equations_in(root)

    @staticmethod
    def linked_by(href: str) -> bool:
        return REFERENCE_PREFIX in href


def number_equations(root: Element) -> None:
    for number, equation in enumerate(component.equations_in(root), start=1):
        component.set_number(equation, number)


def write_reference(link: Element, labels: dict[str, str]) -> None:
    href = html.attribute(link, "href")
    if href not in labels:
        raise EquationError(
            f"Expected the equation reference '{href}' to link to an equation on the "
            f"same page, but the page has only {', '.join(labels) or 'no equations'}."
        )
    html.set_text(link, labels[href])


def makeExtension() -> EquationExtension:
    return EquationExtension()
