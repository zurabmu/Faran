import re
from collections.abc import Iterator
from itertools import count
from typing import Final
from xml.etree.ElementTree import Element

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block, type_string

from docs.extensions.html import html
from docs.extensions.numbering import numbering

ELEMENT: Final = "faran-algorithm"
ALGORITHM_PREFIX: Final = "algorithm-"
LINE_PREFIX: Final = "line-"
PARTS: Final = ["numbered list", "Input", "bulleted list", "Output", "bulleted list"]
STAGE_BODY: Final = ["numbered list"]
LINE_ID: Final = re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$")
TARGET_PREFIXES: Final = (ALGORITHM_PREFIX, LINE_PREFIX)


class AlgorithmError(Exception):
    """Raised when an algorithm block or a reference to an algorithm or a line is invalid."""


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
    OPTIONS = {"name": ("", type_string)}

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        name = self.options["name"]
        verify_header(self.argument, name=name)
        return component.create(parent, algorithm=self.argument, name=name)

    def on_end(self, block: Element) -> None:
        lines, inputs, outputs = parts_of(block)
        component.place_in_slots(lines=lines, inputs=inputs, outputs=outputs)

    def on_inline_end(self, block: Element) -> None:
        for item in component.symbols_of(block):
            verify_starts_with_symbol(item, algorithm=self.argument)
        read_steps(
            component.lines_of(block), algorithm=self.argument, numbers=count(start=1)
        )


class AlgorithmNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_algorithms(root)
        labels = numbering.labels_of(targets.all_in(root))
        for link in html.links_in(root):
            if is_reference(link):
                write_reference(link, labels)


class AlgorithmExtension(BlocksExtension):
    """Adds the `/// algorithm` block, described in `AlgorithmBlock`."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(AlgorithmBlock, self.getConfigs())
        md.treeprocessors.register(AlgorithmNumbers(md), "algorithm_numbers", 19)


def verify_header(algorithm: str, *, name: str) -> None:
    if not algorithm.startswith(ALGORITHM_PREFIX):
        raise AlgorithmError(
            f"Expected the ID of an algorithm to start with '{ALGORITHM_PREFIX}', but "
            f"the ID is '{algorithm}'."
        )
    if name.strip() == "":
        raise AlgorithmError(
            f"Expected the algorithm '{algorithm}' to have a name, such as "
            "'name: MPPI planner step', but the algorithm has none."
        )


def parts_of(algorithm: Element) -> tuple[Element, Element, Element]:
    found = html.outline_of(algorithm)
    if found != PARTS:
        raise AlgorithmError(
            f"Expected the algorithm '{html.attribute(algorithm, 'id')}' to contain a "
            "numbered list of lines, the paragraph 'Input' with a list, and the "
            "paragraph 'Output' with a list, but the algorithm contains "
            f"{', '.join(found) or 'nothing'}."
        )
    lines, input_label, inputs, output_label, outputs = html.children_of(algorithm)
    html.remove_children(algorithm, [input_label, output_label])
    return lines, inputs, outputs


def verify_starts_with_symbol(item: Element, *, algorithm: str) -> None:
    if not html.starts_with_math(item):
        raise AlgorithmError(
            f"Expected every input and output of the algorithm '{algorithm}' to start "
            f"with inline math, but one starts with '{html.text_of(item)[:40]}'."
        )


def read_steps(steps: Element, *, algorithm: str, numbers: Iterator[int]) -> None:
    for item in html.items_of(steps):
        head = html.ensure_paragraph_at_start(item)
        names_stage = html.contains_only_emphasis(head)
        if names_stage:
            mark_stage(item, name=head, algorithm=algorithm)
        else:
            mark_line(item, line=head, number=next(numbers), algorithm=algorithm)
        for body in html.numbered_lists_in(item):
            read_steps(body, algorithm=algorithm, numbers=numbers)


def mark_stage(item: Element, *, name: Element, algorithm: str) -> None:
    after_name = html.outline_of(item)[1:]
    if after_name != STAGE_BODY:
        raise AlgorithmError(
            f"Expected the stage '{html.text_of(name)}' of the algorithm "
            f"'{algorithm}' to contain only the name of the stage and a numbered list of "
            f"lines, but the stage also contains {', '.join(after_name) or 'no lines'}."
        )
    component.mark_stage(item)


def mark_line(item: Element, *, line: Element, number: int, algorithm: str) -> None:
    component.set_line_number(item, number)
    line_id = take_line_id(line)
    if line_id == "":
        return
    if not line_id.startswith(LINE_PREFIX):
        raise AlgorithmError(
            f"Expected the ID of line {number} of the algorithm '{algorithm}' to start "
            f"with '{LINE_PREFIX}', but the ID is '{line_id}'."
        )
    component.set_line_id(item, line_id)


def take_line_id(line: Element) -> str:
    text = html.trailing_text(line)
    found = LINE_ID.search(text)
    if found is None:
        return ""
    html.replace_trailing_text(line, text[: found.start()])
    return found["id"]


class component:
    @staticmethod
    def create(parent: Element, *, algorithm: str, name: str) -> Element:
        return html.add_child(
            parent, tag=ELEMENT, attributes={"id": algorithm, "name": name}
        )

    @staticmethod
    def place_in_slots(*, lines: Element, inputs: Element, outputs: Element) -> None:
        html.place_in_slot(lines, "lines")
        html.place_in_slot(inputs, "inputs")
        html.place_in_slot(outputs, "outputs")

    @staticmethod
    def lines_of(algorithm: Element) -> Element:
        return html.child_in_slot(algorithm, "lines")

    @staticmethod
    def symbols_of(algorithm: Element) -> list[Element]:
        inputs = html.child_in_slot(algorithm, "inputs")
        outputs = html.child_in_slot(algorithm, "outputs")
        return [*html.items_of(inputs), *html.items_of(outputs)]

    @staticmethod
    def set_number(algorithm: Element, number: int) -> None:
        html.set_attribute(algorithm, "number", str(number))

    @staticmethod
    def mark_stage(item: Element) -> None:
        html.set_boolean_attribute(item, "stage")

    @staticmethod
    def set_line_number(item: Element, number: int) -> None:
        html.set_attribute(item, "number", str(number))

    @staticmethod
    def set_line_id(item: Element, line_id: str) -> None:
        html.set_attribute(item, "id", line_id)

    @staticmethod
    def algorithms_in(root: Element) -> list[Element]:
        return html.find_all(root, tag=ELEMENT)

    @staticmethod
    def linked_lines_in(root: Element) -> list[Element]:
        return html.find_all(root, tag="li", attributes=["number", "id"])


class targets:
    @staticmethod
    def all_in(root: Element) -> list[Element]:
        return [*component.algorithms_in(root), *component.linked_lines_in(root)]

    @staticmethod
    def linked_by(href: str) -> bool:
        return any(f"#{prefix}" in href for prefix in TARGET_PREFIXES)


def number_algorithms(root: Element) -> None:
    for number, algorithm in enumerate(component.algorithms_in(root), start=1):
        component.set_number(algorithm, number)


def is_reference(link: Element) -> bool:
    return html.is_empty(link) and targets.linked_by(html.attribute(link, "href"))


def write_reference(link: Element, labels: dict[str, str]) -> None:
    href = html.attribute(link, "href")
    if href not in labels:
        raise AlgorithmError(
            f"Expected the reference '{href}' to link to an algorithm or a line on the "
            f"same page, but the page has only {', '.join(labels) or 'no algorithms'}."
        )
    html.set_text(link, labels[href])


def makeExtension() -> AlgorithmExtension:
    return AlgorithmExtension()
