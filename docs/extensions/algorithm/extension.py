import re
from typing import Final
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.algorithm.generator import AlgorithmGenerator
from docs.extensions.algorithm.parser import AlgorithmParser, Content
from docs.extensions.block import TypedBlock
from docs.extensions.html import html
from docs.extensions.numbering import numbering

CONFIG: Final = AlgorithmConfig(
    tag="faran-algorithm",
    algorithm_prefix="algorithm-",
    line_prefix="line-",
    input_paragraph="Input",
    output_paragraph="Output",
    line_id=re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$"),
)
parse: Final = AlgorithmParser(CONFIG)
generate: Final = AlgorithmGenerator(CONFIG)


class AlgorithmOptions(msgspec.Struct, frozen=True):
    name: str = ""


class AlgorithmBlock(TypedBlock[AlgorithmOptions]):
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

    Write the lines of the algorithm as a numbered list. Lines are numbered in list
    order, but an item with only italic text is a stage and gets no number. Any
    paragraph after the first paragraph of a line belongs to the note of the line. To
    give a loop, a branch or a stage a body, nest a numbered list in the item. Below the
    lines come the paragraphs `Input` and `Output`, each followed by a list whose items
    start with a symbol in inline math.

    The ID of the algorithm follows `/// algorithm |` and must start with `algorithm-`.
    To give a line an ID, end the line with the ID in braces, such as
    `{#line-mppi-rollouts}`. Line IDs need the prefix `line-`. The text of an empty
    link, such as `line [](#line-mppi-rollouts)`, becomes the number of the target.
    Algorithms are numbered in page order. A link to an algorithm or a line on another
    page raises `AlgorithmError`.
    """

    NAME = "algorithm"

    @property
    def algorithm(self) -> str:
        return self.argument

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        algorithm = parse.algorithm(self.algorithm, name=self.typed_options.name)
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
