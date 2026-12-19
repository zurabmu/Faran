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
    r"""An algorithm as pseudocode, with inputs and outputs:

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

    Each item of the numbered list is a line, except an item with only italic text,
    which is a stage. Lines are numbered in list order, and stages are not. Paragraphs
    after the first paragraph of a line are the note of the line, and a nested numbered
    list is the body of a loop, a branch or a stage. The paragraphs `Input` and `Output`
    are each followed by a list, and each item of these lists starts with a symbol in
    inline math.

    Algorithm IDs start with `algorithm-`. Line IDs start with `line-` and go in braces
    at the end of the line. An empty link to an ID, such as
    `line [](#line-mppi-rollouts)`, gets the number of the line or the algorithm as the
    text of the link. Algorithms are numbered in page order, and a link to an algorithm
    or to a line must be on the page of the algorithm.
    """

    NAME = "algorithm"
    ARGUMENT = True
    OPTIONS = header.declared_options(AlgorithmOptions)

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
