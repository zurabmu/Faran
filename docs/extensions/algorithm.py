import re
from collections.abc import Iterator
from itertools import count, takewhile
from typing import Final
from xml.etree.ElementTree import Element, SubElement

from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block, type_string

from docs.extensions.legend import legend

ELEMENT: Final = "faran-algorithm"
ALGORITHM_PREFIX: Final = "algorithm-"
LINE_PREFIX: Final = "line-"
PARTS: Final = ["ol", "Input", "ul", "Output", "ul"]
LINE_ID: Final = re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$")
BLOCK_TAGS: Final = frozenset({"p", "ol", "ul", "div", "pre", "blockquote", "table"})
LINKED_LINES: Final = ".//li[@number][@id]"
TARGET_PREFIXES: Final = (ALGORITHM_PREFIX, LINE_PREFIX)


class AlgorithmError(Exception):
    """Raised when an algorithm block or a reference to an algorithm or a line is invalid.

    An algorithm block is invalid if its id does not start with `algorithm-`, it has no
    name, it does not hold the lines, the inputs and the outputs in this order, an input
    or an output does not start with inline math, a stage holds more than its name and
    its lines, or the id of a line does not start with `line-`. A reference is invalid if
    no algorithm or line on the same page has the id it links to.
    """


class AlgorithmBlock(Block):
    r"""The lines of an algorithm as pseudocode, followed by its inputs and outputs.

    Write `/// algorithm | <id>` with a `name` around a numbered list of the lines, the
    paragraph `Input` with a list of the inputs, and the paragraph `Output` with a list
    of the outputs. The id starts with `algorithm-`:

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

    The first paragraph of an item is the line. Further paragraphs are the note of the
    line, which a reader sees when pointing at the line. A nested numbered list is the
    body of a loop or a branch. Write keywords, such as **for**, in bold. An item that
    holds only text in italics is a stage, which names the lines in its nested list.
    A stage can hold further stages. Each input and output starts with a symbol as
    inline math, followed by a sentence that says what the symbol stands for.

    Algorithms are numbered in the order they appear on the page, and the lines of each
    algorithm in the order they appear in it. Stages are not numbered. To refer to a
    line, end the line with an id that starts with `line-`, such as `{#line-mppi-rollouts}`,
    and write an empty link to the id, such as `line [](#line-mppi-rollouts)`, which
    shows the number of the line. An empty link to the id of an algorithm shows the
    number of the algorithm. The algorithm must be on the same page as the link.
    """

    NAME = "algorithm"
    ARGUMENT = True
    OPTIONS = {"name": ("", type_string)}

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        name = self.options["name"]
        verify_header(self.argument, name=name)
        return SubElement(parent, ELEMENT, {"id": self.argument, "name": name})

    def on_end(self, block: Element) -> None:
        lines, inputs, outputs = parts_of(block)
        lines.set("slot", "lines")
        inputs.set("slot", "inputs")
        outputs.set("slot", "outputs")

    def on_inline_end(self, block: Element) -> None:
        for item in block.iterfind("ul/li"):
            verify_starts_with_symbol(item, algorithm=self.argument)
        for lines in block.iterfind("ol"):
            read_steps(lines, algorithm=self.argument, numbers=count(start=1))


class AlgorithmNumbers(Treeprocessor):
    def run(self, root: Element) -> None:
        number_algorithms(root)
        labels = reference_labels(root)
        for link in root.iter("a"):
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
            f"Expected the id of the algorithm '{algorithm}' to start with "
            f"'{ALGORITHM_PREFIX}', but it does not."
        )
    if name.strip() == "":
        raise AlgorithmError(
            f"Expected the algorithm '{algorithm}' to have a name, such as "
            "'name: MPPI planner step', but it has none."
        )


def parts_of(algorithm: Element) -> tuple[Element, Element, Element]:
    children = list(algorithm)
    found = [part_name(child) for child in children]
    if found != PARTS:
        raise AlgorithmError(
            f"Expected the algorithm '{algorithm.get('id')}' to hold a numbered list of "
            "lines, the paragraph 'Input' with a list, and the paragraph 'Output' with a "
            f"list, but it holds {', '.join(found) or 'nothing'}."
        )
    lines, input_label, inputs, output_label, outputs = children
    algorithm.remove(input_label)
    algorithm.remove(output_label)
    return lines, inputs, outputs


def part_name(child: Element) -> str:
    return (child.text or "").strip() if child.tag == "p" else child.tag


def verify_starts_with_symbol(item: Element, *, algorithm: str) -> None:
    if not legend.starts_with_symbol(item):
        raise AlgorithmError(
            f"Expected every input and output of the algorithm '{algorithm}' to start "
            f"with inline math, but one starts with '{''.join(item.itertext())[:40]}'."
        )


def read_steps(steps: Element, *, algorithm: str, numbers: Iterator[int]) -> None:
    for item in steps.findall("li"):
        head = head_of(item)
        if is_stage_name(head):
            mark_stage(item, head=head, algorithm=algorithm)
        else:
            mark_line(item, head=head, number=next(numbers), algorithm=algorithm)
        for body in item.findall("ol"):
            read_steps(body, algorithm=algorithm, numbers=numbers)


def head_of(item: Element) -> Element:
    starts_with_paragraph = (
        (item.text or "").strip() == "" and len(item) > 0 and item[0].tag == "p"
    )
    if starts_with_paragraph:
        return item[0]
    head = Element("p")
    head.text, item.text = item.text, None
    for child in list(takewhile(lambda child: child.tag not in BLOCK_TAGS, item)):
        item.remove(child)
        head.append(child)
    item.insert(0, head)
    return head


def is_stage_name(head: Element) -> bool:
    return (
        len(head) == 1
        and head[0].tag == "em"
        and (head.text or "").strip() == ""
        and (head[0].tail or "").strip() == ""
    )


def mark_stage(item: Element, *, head: Element, algorithm: str) -> None:
    others = [child.tag for child in item if child is not head]
    if others != ["ol"]:
        raise AlgorithmError(
            f"Expected the stage '{''.join(head.itertext())}' of the algorithm "
            f"'{algorithm}' to hold only its name and a numbered list of lines, but it "
            f"also holds {', '.join(others) or 'no lines'}."
        )
    item.set("stage", "")


def mark_line(item: Element, *, head: Element, number: int, algorithm: str) -> None:
    item.set("number", str(number))
    line_id = take_line_id(head)
    if line_id == "":
        return
    if not line_id.startswith(LINE_PREFIX):
        raise AlgorithmError(
            f"Expected the id of line {number} of the algorithm '{algorithm}' to start "
            f"with '{LINE_PREFIX}', but it is '{line_id}'."
        )
    item.set("id", line_id)


def take_line_id(head: Element) -> str:
    last = head[-1] if len(head) > 0 else None
    text = (head.text if last is None else last.tail) or ""
    found = LINE_ID.search(text)
    if found is None:
        return ""
    rest = text[: found.start()]
    if last is None:
        head.text = rest
    else:
        last.tail = rest
    return found["id"]


class targets:
    @staticmethod
    def algorithms_in(root: Element) -> list[Element]:
        return list(root.iter(ELEMENT))

    @staticmethod
    def all_in(root: Element) -> list[Element]:
        return [*targets.algorithms_in(root), *root.iterfind(LINKED_LINES)]

    @staticmethod
    def href_of(target: Element) -> str:
        return f"#{target.attrib['id']}"

    @staticmethod
    def label_of(target: Element) -> str:
        return target.attrib["number"]

    @staticmethod
    def linked_by(href: str) -> bool:
        return any(f"#{prefix}" in href for prefix in TARGET_PREFIXES)


def number_algorithms(root: Element) -> None:
    for number, algorithm in enumerate(targets.algorithms_in(root), start=1):
        algorithm.set("number", str(number))


def reference_labels(root: Element) -> dict[str, str]:
    return {
        targets.href_of(target): targets.label_of(target)
        for target in targets.all_in(root)
    }


def is_reference(link: Element) -> bool:
    is_empty = (link.text or "").strip() == "" and len(link) == 0
    return is_empty and targets.linked_by(link.get("href", ""))


def write_reference(link: Element, labels: dict[str, str]) -> None:
    href = link.get("href", "")
    if href not in labels:
        raise AlgorithmError(
            f"Expected the reference '{href}' to link to an algorithm or a line on the "
            f"same page, but the page has only {', '.join(labels) or 'no algorithms'}."
        )
    link.text = labels[href]


def makeExtension() -> AlgorithmExtension:
    return AlgorithmExtension()
