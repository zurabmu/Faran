from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor

from docs.extensions.block import TypedBlock
from docs.extensions.equation.config import EquationConfig
from docs.extensions.equation.generator import EquationGenerator
from docs.extensions.equation.parser import EquationParser
from docs.extensions.html import html
from docs.extensions.numbering import numbering

CONFIG: Final = EquationConfig(tag="faran-equation", id_prefix="equation-")
parse: Final = EquationParser(CONFIG)
generate: Final = EquationGenerator(CONFIG)


class EquationBlock(TypedBlock):
    """An equation with a list of the symbols in the equation:

        /// equation | equation-mpc

        $$
        x_{t+1} = f(x_t, u_t)
        $$

        - $f$ is the dynamics model.
        - $u_t$ is the control input at step $t$.

        ///

    Start each item of the list with the symbol in inline math. The ID of the equation
    must start with `equation-`. The text of an empty link, such as
    `equation [](#equation-mpc)`, becomes the number of the equation. Equations are
    numbered in page order. A link to an equation on another page raises
    `EquationError`.
    """

    NAME = "equation"

    def on_markdown(self) -> str:
        return "block"

    @property
    def equation(self) -> str:
        return self.argument

    def on_create(self, parent: Element) -> Element:
        return html.add(parent, generate.equation(self.equation))

    def on_inline_end(self, block: Element) -> None:
        content = parse.content(block, equation=self.equation)
        html.replace_children(block, [*generate.parts(content), *content.other_content])


class EquationNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_equations(root)
        numbering.write_references(
            root,
            targets=parse.equations_in(root),
            linked_by=parse.is_reference,
            missing=parse.missing_target,
        )


class EquationExtension(BlocksExtension):
    """Adds the `/// equation` block, described in `EquationBlock`."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(EquationBlock, self.getConfigs())
        md.treeprocessors.register(EquationNumbers(md), "equation_numbers", 19)


def number_equations(root: Element) -> None:
    for number, equation in enumerate(parse.equations_in(root), start=1):
        html.set_attributes(equation, generate.numbered(number))


def makeExtension() -> EquationExtension:
    return EquationExtension()
