import re
from typing import Final
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.algorithm.generator import AlgorithmGenerator
from docs.extensions.algorithm.reader import AlgorithmReader, Line, NumberedAlgorithm
from docs.extensions.backends import documented_backends
from docs.extensions.block import TypedBlock
from docs.extensions.html import html

CONFIG: Final = AlgorithmConfig(
    tag="faran-algorithm",
    algorithm_prefix="algorithm-",
    line_prefix="line-",
    input_paragraph="Input",
    output_paragraph="Output",
    line_marks=re.compile(
        r"\s*\{(?P<backend>[^\s{}#]*)\s*(?:#(?P<id>[^\s{}]*))?\}\s*$"
    ),
    backends=documented_backends(),
)
read: Final = AlgorithmReader(CONFIG)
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

            1. $\mathbf{u}^* \gets$ equation [](#equation-mppi-control) $(\mathbf{u}_1, \dots, \mathbf{u}_M)$

            1. $\mathbf{u}^* \gets \operatorname{clip}(\mathbf{u}^*)$ {JAX #line-mppi-clip}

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
    Algorithms are numbered in page order. An empty link to an algorithm or a line on
    another page raises `AlgorithmError`.

    A line that only one backend computes ends with the backend in braces, such as
    `{JAX}`, or with the backend before the ID, such as `{JAX #line-mppi-clip}`. The
    line and the lines in the body of the line are shown only when the reader chooses
    that backend, and the lines are numbered separately for each backend. An empty link
    to a line whose number differs between the backends raises `AlgorithmError`.
    """

    NAME = "algorithm"

    @property
    def algorithm(self) -> str:
        return self.argument

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        algorithm = generate.algorithm(self.algorithm, name=self.typed_options.name)
        return html.add(parent, algorithm)


class AlgorithmPageProcessor(Treeprocessor):
    def run(self, root: Element) -> None:
        page = read.page(root)
        for algorithm in page.algorithms:
            write_algorithm(algorithm)
        for reference in page.empty_references:
            html.set_text(reference.link, generate.reference(reference))


class AlgorithmExtension(BlocksExtension):
    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(AlgorithmBlock, self.getConfigs())
        md.treeprocessors.register(AlgorithmPageProcessor(md), "algorithm_page", 19)


def write_algorithm(algorithm: NumberedAlgorithm) -> None:
    content = algorithm.content
    html.set_attributes(algorithm.block, generate.numbered(algorithm))
    for line in content.lines:
        write_line(line)
    for stage in content.stages:
        html.ensure_paragraph_at_start(stage.item)
        html.set_attributes(stage.item, generate.stage())
    html.replace_children(algorithm.block, generate.children(content))


def write_line(line: Line) -> None:
    html.ensure_paragraph_at_start(line.item)
    html.remove_at_end_of_start(line.item, CONFIG.line_marks)
    html.set_attributes(line.item, generate.line(line))


def makeExtension() -> AlgorithmExtension:
    return AlgorithmExtension()
