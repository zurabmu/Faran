from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.algorithm.generator import generate
from docs.extensions.algorithm.parser import Content, parse
from docs.extensions.header import header
from docs.extensions.html import html
from docs.extensions.numbering import numbering


class AlgorithmOptions(msgspec.Struct, frozen=True):
    name: str = ""


class AlgorithmBlock(Block):
    r"""The lines of an algorithm as pseudocode, with the inputs and outputs of the algorithm.

    Write `/// algorithm | <ID>` with a `name` around a numbered list of the lines, the
    paragraph `Input` with a list of the inputs, and the paragraph `Output` with a list
    of the outputs. The ID starts with `algorithm-`:

        /// algorithm | algorithm-mppi
            name: MPPI planner step

        1. **for** $m = 1, \dots, M$ {#line-mppi-rollouts}

            The rollouts are independent of each other.

            1. $\mathbf{u}_m \gets \operatorname{sample}(\mathbf{u})$

        1. *[Weighting](#weighting)*

            1. $\mathbf{u}^* \gets$ equation [](#equation-mppi-control)

        1. **return** $\mathbf{u}^*$

        Input

        - $\mathbf{u}$ is the nominal sequence.
        - $M$ is the number of rollouts.

        Output

        - $\mathbf{u}^*$ is the optimal sequence.

        ///

    The first paragraph of a list item is a line. Further paragraphs of the item are the
    note of the line, which is shown when the reader points at or clicks the line. A
    numbered list in the item is the body of a loop or a branch. Keywords, such as
    **for**, are written in bold.

    A list item that contains only text in italics is a stage, and the text is the name
    of the stage. The numbered list in the item contains the lines and the substages of
    the stage.

    Each input and output starts with a symbol as inline math, followed by a description
    of the symbol.

    The algorithms on a page are numbered in page order. The lines of an algorithm are
    numbered from 1 in the order of the list, and stages get no number. To refer to a
    line, put an ID that starts with `line-` in braces at the end of the line, such as
    `{#line-mppi-rollouts}`. An empty link to the ID gets the number of the line as the
    text of the link, as in `line [](#line-mppi-rollouts)`. An empty link to the ID of
    an algorithm gets the number of the algorithm. Algorithms and lines can be referred
    to only from the page of the algorithm.
    """

    NAME = "algorithm"
    ARGUMENT = True
    OPTIONS = header.options_spec(AlgorithmOptions)

    @property
    def algorithm(self) -> str:
        return header.argument_of(self)

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        name = header.options_of(self, AlgorithmOptions).name
        algorithm = parse.header(self.algorithm, name=name)
        return html.add(parent, generate.algorithm(algorithm))

    def on_inline_end(self, block: Element) -> None:
        content = parse.content(block, algorithm=self.algorithm)
        mark_steps(content)
        html.replace_children(block, generate.parts(content))


class AlgorithmNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_algorithms(root)
        numbering.write_references(
            root,
            targets=parse.targets_in(root),
            linked_by=parse.is_reference,
            missing=parse.missing_target,
        )


class AlgorithmExtension(BlocksExtension):
    """Adds the `/// algorithm` block, described in `AlgorithmBlock`."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(AlgorithmBlock, self.getConfigs())
        md.treeprocessors.register(AlgorithmNumbers(md), "algorithm_numbers", 19)


def mark_steps(content: Content) -> None:
    for line in content.lines:
        html.set_attributes(line.item, generate.line(line))
    for stage in content.stages:
        html.set_attributes(stage.item, generate.stage())


def number_algorithms(root: Element) -> None:
    for number, algorithm in enumerate(parse.algorithms_in(root), start=1):
        html.set_attributes(algorithm, generate.numbered(number))


def makeExtension() -> AlgorithmExtension:
    return AlgorithmExtension()
