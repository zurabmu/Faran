from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor

from docs.extensions.block import TypedBlock
from docs.extensions.equation.config import EquationConfig
from docs.extensions.equation.generator import EquationGenerator
from docs.extensions.equation.reader import EquationReader, NumberedEquation
from docs.extensions.html import html

CONFIG: Final = EquationConfig(tag="faran-equation", id_prefix="equation-")
read: Final = EquationReader(CONFIG)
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


class EquationPageProcessor(Treeprocessor):
    def run(self, root: Element) -> None:
        page = read.page(read.equations_in(root), root=root)
        for equation in page.equations:
            write_equation(equation)
        for reference in page.references:
            html.set_text(reference.link, generate.reference(reference))


class EquationExtension(BlocksExtension):
    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(EquationBlock, self.getConfigs())
        md.treeprocessors.register(EquationPageProcessor(md), "equation_page", 19)


def write_equation(equation: NumberedEquation) -> None:
    html.set_attributes(equation.block, generate.numbered(equation.number))
    parts = generate.parts(equation.content)
    html.replace_children(equation.block, [*parts, *equation.content.other_content])


def makeExtension() -> EquationExtension:
    return EquationExtension()
