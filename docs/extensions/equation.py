from typing import Final
from xml.etree.ElementTree import Element, SubElement

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.legend import legend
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
        return SubElement(parent, ELEMENT, {"id": self.argument})

    def on_end(self, block: Element) -> None:
        formula_of(block).set("slot", "formula")
        for symbols in block.findall("ul"):
            symbols.set("slot", "symbols")

    def on_inline_end(self, block: Element) -> None:
        for item in block.iterfind("ul/li"):
            verify_starts_with_symbol(item, equation=self.argument)


class EquationNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_equations(root)
        labels = numbering.labels_of(targets.all_in(root))
        for link in root.iter("a"):
            if targets.linked_by(link.get("href", "")):
                write_reference(link, labels)


class EquationExtension(BlocksExtension):
    """Adds the `/// equation` block, described in `EquationBlock`."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(EquationBlock, self.getConfigs())
        md.treeprocessors.register(EquationNumbers(md), "equation_numbers", 19)


def formula_of(equation: Element) -> Element:
    formulas = [child for child in equation if "arithmatex" in child.get("class", "")]
    if len(formulas) != 1:
        raise EquationError(
            f"Expected the equation '{equation.get('id')}' to hold one display "
            f"formula, but the equation holds {len(formulas)}."
        )
    (formula,) = formulas
    return formula


def verify_starts_with_symbol(item: Element, *, equation: str) -> None:
    if not legend.starts_with_symbol(item):
        raise EquationError(
            f"Expected every item in the symbol list of the equation '{equation}' to "
            f"start with inline math, but one starts with "
            f"'{''.join(item.itertext())[:40]}'."
        )


class targets:
    @staticmethod
    def all_in(root: Element) -> list[Element]:
        return list(root.iter(ELEMENT))

    @staticmethod
    def linked_by(href: str) -> bool:
        return REFERENCE_PREFIX in href


def number_equations(root: Element) -> None:
    for number, equation in enumerate(targets.all_in(root), start=1):
        equation.set("number", f"({number})")


def write_reference(link: Element, labels: dict[str, str]) -> None:
    href = link.get("href", "")
    if href not in labels:
        raise EquationError(
            f"Expected the equation reference '{href}' to link to an equation on the "
            f"same page, but the page has only {', '.join(labels) or 'no equations'}."
        )
    link.text = labels[href]


def makeExtension() -> EquationExtension:
    return EquationExtension()
