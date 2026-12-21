from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from itertools import count
from xml.etree.ElementTree import Element

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.html import html
from docs.extensions.numbering import Reference, numbering


class AlgorithmError(Exception):
    pass


@dataclass(frozen=True)
class Algorithm:
    id: str
    name: str


@dataclass(frozen=True)
class Line:
    item: Element
    number: int
    id: str


@dataclass(frozen=True)
class Stage:
    item: Element


@dataclass(frozen=True)
class Content:
    line_list: Element
    input_list: Element
    output_list: Element
    lines: tuple[Line, ...]
    stages: tuple[Stage, ...]


@dataclass(frozen=True)
class NumberedAlgorithm:
    id: str
    block: Element
    number: int
    content: Content


@dataclass(frozen=True)
class AlgorithmPage:
    algorithms: tuple[NumberedAlgorithm, ...]
    references: tuple[Reference, ...]


@dataclass(frozen=True)
class AlgorithmReader:
    config: AlgorithmConfig

    def algorithm(self, algorithm: str, *, name: str) -> Algorithm:
        prefix = self.config.algorithm_prefix
        if not algorithm.startswith(prefix):
            raise AlgorithmError(
                f"Expected the ID of an algorithm to start with '{prefix}', "
                f"but the ID is '{algorithm}'."
            )
        if name.strip() == "":
            raise AlgorithmError(
                f"Expected the algorithm '{algorithm}' to have a name, such as "
                "'name: MPPI planner step', but the algorithm has none."
            )
        return Algorithm(id=algorithm, name=name)

    def algorithms_in(self, root: Element) -> list[tuple[str, Element]]:
        return [
            (html.attribute(block, "id"), block)
            for block in html.find_all(root, tag=self.config.tag)
        ]

    def page(
        self, algorithms: Sequence[tuple[str, Element]], *, root: Element
    ) -> AlgorithmPage:
        numbered = tuple(
            self._numbered(algorithm, block=block, number=number)
            for number, (algorithm, block) in enumerate(algorithms, start=1)
        )
        references = numbering.references(
            html.links_in(root),
            targets=targets_of(numbered),
            linked_by=self._is_reference,
            missing=self._missing_target,
        )
        return AlgorithmPage(algorithms=numbered, references=references)

    def _numbered(
        self, algorithm: str, *, block: Element, number: int
    ) -> NumberedAlgorithm:
        content = self._content(block, algorithm=algorithm)
        return NumberedAlgorithm(
            id=algorithm, block=block, number=number, content=content
        )

    def _content(self, block: Element, *, algorithm: str) -> Content:
        line_list, input_list, output_list = self._lists_of(block, algorithm=algorithm)
        for item in [*html.items_of(input_list), *html.items_of(output_list)]:
            verify_starts_with_symbol(item, algorithm=algorithm)
        lines, stages = self._steps_of(line_list, algorithm=algorithm)
        return Content(
            line_list=line_list,
            input_list=input_list,
            output_list=output_list,
            lines=lines,
            stages=stages,
        )

    def _is_reference(self, href: str) -> bool:
        prefixes = [self.config.algorithm_prefix, self.config.line_prefix]
        return any(f"#{prefix}" in href for prefix in prefixes)

    def _missing_target(self, href: str, available: Collection[str]) -> AlgorithmError:
        return AlgorithmError(
            f"Expected the reference '{href}' to link to an algorithm or a line on the "
            f"same page, but the page has only {', '.join(available) or 'no algorithms'}."
        )

    def _lists_of(
        self, block: Element, *, algorithm: str
    ) -> tuple[Element, Element, Element]:
        inputs, outputs = self.config.input_paragraph, self.config.output_paragraph
        expected = ["numbered list", inputs, "bulleted list", outputs, "bulleted list"]
        found = html.outline_of(block)
        if found != expected:
            raise AlgorithmError(
                f"Expected the algorithm '{algorithm}' to contain a numbered list of "
                f"lines, the paragraph '{inputs}' with a list, and the paragraph "
                f"'{outputs}' with a list, but the algorithm contains "
                f"{', '.join(found) or 'nothing'}."
            )
        line_list, _, input_list, _, output_list = html.children_of(block)
        return line_list, input_list, output_list

    def _steps_of(
        self, line_list: Element, *, algorithm: str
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
                lines.append(
                    self._line_of(item, head=head, number=number, algorithm=algorithm)
                )
        return tuple(lines), tuple(stages)

    def _line_of(
        self, item: Element, *, head: Element, number: int, algorithm: str
    ) -> Line:
        line_id = html.remove_from_trailing_text(head, self.config.line_id, group="id")
        prefix = self.config.line_prefix
        if line_id != "" and not line_id.startswith(prefix):
            raise AlgorithmError(
                f"Expected the ID of line {number} of the algorithm '{algorithm}' to "
                f"start with '{prefix}', but the ID is '{line_id}'."
            )
        return Line(item=item, number=number, id=line_id)


def verify_starts_with_symbol(item: Element, *, algorithm: str) -> None:
    if not html.starts_with_math(item):
        raise AlgorithmError(
            f"Expected every input and output of the algorithm '{algorithm}' to start "
            f"with inline math, but one starts with '{html.text_of(item)[:40]}'."
        )


def items_in_order(step_list: Element) -> Iterator[Element]:
    for item in html.items_of(step_list):
        yield item
        for body in html.numbered_lists_in(item):
            yield from items_in_order(body)


def stage_of(item: Element, *, name: Element, algorithm: str) -> Stage:
    after_name = html.outline_of(item)[1:]
    if after_name != ["numbered list"]:
        raise AlgorithmError(
            f"Expected the stage '{html.text_of(name)}' of the algorithm "
            f"'{algorithm}' to contain only the name of the stage and a numbered list of "
            f"lines, but the stage also contains {', '.join(after_name) or 'no lines'}."
        )
    return Stage(item)


def targets_of(algorithms: Sequence[NumberedAlgorithm]) -> dict[str, int]:
    algorithm_numbers = {algorithm.id: algorithm.number for algorithm in algorithms}
    line_numbers = {
        line.id: line.number
        for algorithm in algorithms
        for line in algorithm.content.lines
        if line.id != ""
    }
    return {**algorithm_numbers, **line_numbers}
