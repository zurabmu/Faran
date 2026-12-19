import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from itertools import count
from typing import Final
from xml.etree.ElementTree import Element

from docs.extensions.html import html

ELEMENT: Final = "faran-algorithm"
NUMBER_ATTRIBUTE: Final = "number"
ID_ATTRIBUTE: Final = "id"
ALGORITHM_PREFIX: Final = "algorithm-"
LINE_PREFIX: Final = "line-"
PARTS: Final = ["numbered list", "Input", "bulleted list", "Output", "bulleted list"]
STAGE_BODY: Final = ["numbered list"]
LINE_ID: Final = re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$")
TARGET_PREFIXES: Final = (ALGORITHM_PREFIX, LINE_PREFIX)


class AlgorithmError(Exception):
    """Raised when an algorithm block or a reference to an algorithm or a line is invalid."""


@dataclass(frozen=True)
class Algorithm:
    """The header of an algorithm block."""

    id: str
    name: str


@dataclass(frozen=True)
class Line:
    """A numbered line of an algorithm. `id` is empty when the line has no ID."""

    item: Element
    number: int
    id: str


@dataclass(frozen=True)
class Stage:
    item: Element


@dataclass(frozen=True)
class Content:
    """The content of an algorithm block. `lines` and `stages` are in page order."""

    line_list: Element
    input_list: Element
    output_list: Element
    lines: tuple[Line, ...]
    stages: tuple[Stage, ...]


class parse:
    """Functions that read algorithm blocks and the references to algorithms and lines.
    The syntax is described in the docstring of `AlgorithmBlock`."""

    @staticmethod
    def header(algorithm: str, *, name: str) -> Algorithm:
        """Raises `AlgorithmError` when `algorithm` is not a valid ID or `name` is empty."""
        if not algorithm.startswith(ALGORITHM_PREFIX):
            raise AlgorithmError(
                f"Expected the ID of an algorithm to start with '{ALGORITHM_PREFIX}', "
                f"but the ID is '{algorithm}'."
            )
        if name.strip() == "":
            raise AlgorithmError(
                f"Expected the algorithm '{algorithm}' to have a name, such as "
                "'name: MPPI planner step', but the algorithm has none."
            )
        return Algorithm(id=algorithm, name=name)

    @staticmethod
    def content(block: Element, *, algorithm: str) -> Content:
        """Reads `block` after inline processing. The ID of each line is taken out of
        the text of the line, and text at the start of a list item is put in a
        paragraph. Raises `AlgorithmError` when the content is invalid."""
        line_list, input_list, output_list = lists_of(block, algorithm=algorithm)
        for item in [*html.items_of(input_list), *html.items_of(output_list)]:
            verify_starts_with_symbol(item, algorithm=algorithm)
        lines, stages = steps_of(line_list, algorithm=algorithm)
        return Content(
            line_list=line_list,
            input_list=input_list,
            output_list=output_list,
            lines=lines,
            stages=stages,
        )

    @staticmethod
    def algorithms_in(root: Element) -> list[Element]:
        """Returns the elements of the algorithm blocks in `root`, in page order."""
        return html.find_all(root, tag=ELEMENT)

    @staticmethod
    def targets_in(root: Element) -> list[Element]:
        """Returns the elements in `root` that a reference can link to: the algorithms
        and the lines with an ID."""
        lines = html.find_all(
            root, tag="li", attributes=[NUMBER_ATTRIBUTE, ID_ATTRIBUTE]
        )
        return [*parse.algorithms_in(root), *lines]

    @staticmethod
    def is_reference(href: str) -> bool:
        """Returns whether `href` links to an algorithm or a line."""
        return any(f"#{prefix}" in href for prefix in TARGET_PREFIXES)

    @staticmethod
    def missing_target(href: str, available: Collection[str]) -> AlgorithmError:
        """Returns the error for a reference whose target is not one of the IDs in
        `available`."""
        return AlgorithmError(
            f"Expected the reference '{href}' to link to an algorithm or a line on the "
            f"same page, but the page has only {', '.join(available) or 'no algorithms'}."
        )


def lists_of(block: Element, *, algorithm: str) -> tuple[Element, Element, Element]:
    found = html.outline_of(block)
    if found != PARTS:
        raise AlgorithmError(
            f"Expected the algorithm '{algorithm}' to contain a numbered list of lines, "
            "the paragraph 'Input' with a list, and the paragraph 'Output' with a list, "
            f"but the algorithm contains {', '.join(found) or 'nothing'}."
        )
    line_list, _, input_list, _, output_list = html.children_of(block)
    return line_list, input_list, output_list


def verify_starts_with_symbol(item: Element, *, algorithm: str) -> None:
    if not html.starts_with_math(item):
        raise AlgorithmError(
            f"Expected every input and output of the algorithm '{algorithm}' to start "
            f"with inline math, but one starts with '{html.text_of(item)[:40]}'."
        )


def steps_of(
    line_list: Element, *, algorithm: str
) -> tuple[tuple[Line, ...], tuple[Stage, ...]]:
    lines: list[Line] = []
    stages: list[Stage] = []
    numbers = count(start=1)
    for item in items_in_order(line_list):
        head = html.ensure_paragraph_at_start(item)
        names_stage = html.contains_only_emphasis(head)
        if names_stage:
            stages.append(stage_of(item, name=head, algorithm=algorithm))
        else:
            number = next(numbers)
            lines.append(line_of(item, head=head, number=number, algorithm=algorithm))
    return tuple(lines), tuple(stages)


def items_in_order(step_list: Element) -> Iterator[Element]:
    for item in html.items_of(step_list):
        yield item
        for body in html.numbered_lists_in(item):
            yield from items_in_order(body)


def stage_of(item: Element, *, name: Element, algorithm: str) -> Stage:
    after_name = html.outline_of(item)[1:]
    if after_name != STAGE_BODY:
        raise AlgorithmError(
            f"Expected the stage '{html.text_of(name)}' of the algorithm "
            f"'{algorithm}' to contain only the name of the stage and a numbered list of "
            f"lines, but the stage also contains {', '.join(after_name) or 'no lines'}."
        )
    return Stage(item)


def line_of(item: Element, *, head: Element, number: int, algorithm: str) -> Line:
    line_id = html.take_from_trailing_text(head, LINE_ID, group="id")
    if line_id != "" and not line_id.startswith(LINE_PREFIX):
        raise AlgorithmError(
            f"Expected the ID of line {number} of the algorithm '{algorithm}' to start "
            f"with '{LINE_PREFIX}', but the ID is '{line_id}'."
        )
    return Line(item=item, number=number, id=line_id)
