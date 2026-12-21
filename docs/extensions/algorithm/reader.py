from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import count
from xml.etree.ElementTree import Element

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.html import html
from docs.extensions.numbering import Reference, numbering


class AlgorithmError(Exception):
    pass


@dataclass(frozen=True)
class Line:
    item: Element
    number: int
    id: str


@dataclass(frozen=True)
class Stage:
    item: Element


@dataclass(frozen=True)
class AlgorithmContent:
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
    content: AlgorithmContent


@dataclass(frozen=True)
class AlgorithmPage:
    algorithms: tuple[NumberedAlgorithm, ...]
    empty_references: tuple[Reference, ...]


@dataclass(frozen=True)
class AlgorithmReader:
    config: AlgorithmConfig

    def page(self, root: Element) -> AlgorithmPage:
        blocks = html.find_all(root, tag=self.config.tag)
        algorithms = tuple(
            self._algorithm(block, number=number)
            for number, block in enumerate(blocks, start=1)
        )
        empty_references = numbering.empty_references(
            html.links_in(root),
            targets=targets_of(algorithms),
            linked_by=self._is_reference,
            missing=self._missing_target,
        )
        return AlgorithmPage(algorithms=algorithms, empty_references=empty_references)

    def _algorithm(self, block: Element, *, number: int) -> NumberedAlgorithm:
        algorithm = html.attribute(block, "id")
        self._verify_id_and_name(algorithm, name=html.attribute(block, "name"))
        content = self._content(block, algorithm=algorithm)
        return NumberedAlgorithm(
            id=algorithm, block=block, number=number, content=content
        )

    def _verify_id_and_name(self, algorithm: str, *, name: str) -> None:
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

    def _content(self, block: Element, *, algorithm: str) -> AlgorithmContent:
        self._verify_outline(block, algorithm=algorithm)
        line_list, _, input_list, _, output_list = html.children_of(block)
        for item in [*html.items_of(input_list), *html.items_of(output_list)]:
            verify_starts_with_symbol(item, algorithm=algorithm)
        lines, stages = self._steps_of(line_list, algorithm=algorithm)
        return AlgorithmContent(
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

    def _verify_outline(self, block: Element, *, algorithm: str) -> None:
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

    def _steps_of(
        self, line_list: Element, *, algorithm: str
    ) -> tuple[tuple[Line, ...], tuple[Stage, ...]]:
        lines: list[Line] = []
        stages: list[Stage] = []
        numbers = count(start=1)
        for item in html.items_in_order(line_list):
            if html.starts_with_only_emphasis(item):
                stages.append(stage_of(item, algorithm=algorithm))
            else:
                line = self._line_of(item, number=next(numbers), algorithm=algorithm)
                lines.append(line)
        return tuple(lines), tuple(stages)

    def _line_of(self, item: Element, *, number: int, algorithm: str) -> Line:
        line_id = html.match_at_end_of_start(item, self.config.line_id, group="id")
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


def stage_of(item: Element, *, algorithm: str) -> Stage:
    after_name = html.outline_after_start(item)
    if after_name != ["numbered list"]:
        raise AlgorithmError(
            f"Expected the stage '{html.starting_text_of(item)}' of the algorithm "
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
