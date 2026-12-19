from xml.etree.ElementTree import Element

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.equation.generator import generate
from docs.extensions.equation.parser import parse
from docs.extensions.header import header
from docs.extensions.html import html
from docs.extensions.numbering import numbering


class EquationBlock(Block):
    """An equation with a list of the symbols in the equation:

        /// equation | equation-mpc

        $$
        x_{t+1} = f(x_t, u_t)
        $$

        - $f$ is the dynamics model.
        - $u_t$ is the control input at step $t$.

        ///

    Each list item starts with a symbol in inline math. Equation IDs start with
    `equation-`. An empty link to an ID, such as `equation [](#equation-mpc)`, gets the
    number of the equation as the text of the link. Equations are numbered in page
    order, and a link to an equation must be on the page of the equation.
    """

    NAME = "equation"
    ARGUMENT = True

    def on_markdown(self) -> str:
        return "block"

    @property
    def equation(self) -> str:
        return header.argument_of(self)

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
