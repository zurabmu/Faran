from collections.abc import Collection, Mapping, Sequence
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
    numbers_by_backend: Mapping[str, int]
    id: str

    def is_numbered_alike_in(self, backends: Collection[str]) -> bool:
        numbers = self.numbers_by_backend
        return set(numbers) == set(backends) and len(set(numbers.values())) == 1


@dataclass(frozen=True)
class Stage:
    item: Element


@dataclass(frozen=True)
class ShownItem:
    item: Element
    backends: tuple[str, ...]

    @property
    def is_stage(self) -> bool:
        return html.starts_with_only_emphasis(self.item)


@dataclass(frozen=True)
class AlgorithmContent:
    line_list: Element
    input_list: Element
    output_list: Element
    lines: tuple[Line, ...]
    stages: tuple[Stage, ...]
    has_backend_lines: bool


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
        return AlgorithmPage(
            algorithms=algorithms,
            empty_references=self._empty_references(
                html.links_in(root), algorithms=algorithms
            ),
        )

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
            has_backend_lines=not all(
                line.is_numbered_alike_in(self.config.backends) for line in lines
            ),
        )

    def _empty_references(
        self, links: Sequence[Element], *, algorithms: Sequence[NumberedAlgorithm]
    ) -> tuple[Reference, ...]:
        self._verify_targets_of_empty_links(links, algorithms=algorithms)
        return numbering.empty_references(
            links,
            numbers_by_target=self._numbers_by_target(algorithms),
            linked_by=self._is_reference,
            missing=self._missing_target,
        )

    def _verify_targets_of_empty_links(
        self, links: Sequence[Element], *, algorithms: Sequence[NumberedAlgorithm]
    ) -> None:
        backends = self.config.backends
        varying_lines_by_href = {
            f"#{line.id}": line
            for algorithm in algorithms
            for line in algorithm.content.lines
            if line.id != "" and not line.is_numbered_alike_in(backends)
        }
        for link in links:
            href = html.attribute(link, "href")
            if href in varying_lines_by_href and html.is_empty(link):
                numbers = dict(varying_lines_by_href[href].numbers_by_backend)
                raise AlgorithmError(
                    f"Expected the line '{href}', to which an empty link refers, to have "
                    f"the same number in each of {', '.join(backends)}, but the numbers "
                    f"of the line are {numbers}."
                )

    def _numbers_by_target(
        self, algorithms: Sequence[NumberedAlgorithm]
    ) -> dict[str, int]:
        first_backend = self.config.backends[0]
        algorithm_numbers = {algorithm.id: algorithm.number for algorithm in algorithms}
        line_numbers = {
            line.id: line.numbers_by_backend[first_backend]
            for algorithm in algorithms
            for line in algorithm.content.lines
            if line.id != "" and line.is_numbered_alike_in(self.config.backends)
        }
        return {**algorithm_numbers, **line_numbers}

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
        shown_items = self._shown_items_in(
            line_list, enclosing=self.config.backends, algorithm=algorithm
        )
        stages = tuple(
            stage_of(shown.item, algorithm=algorithm)
            for shown in shown_items
            if shown.is_stage
        )
        lines = self._numbered_lines(
            [shown for shown in shown_items if not shown.is_stage], algorithm=algorithm
        )
        return lines, stages

    def _shown_items_in(
        self, list_element: Element, *, enclosing: tuple[str, ...], algorithm: str
    ) -> list[ShownItem]:
        return [
            shown
            for item in html.items_of(list_element)
            for shown in self._shown_item_and_body(
                item, enclosing=enclosing, algorithm=algorithm
            )
        ]

    def _shown_item_and_body(
        self, item: Element, *, enclosing: tuple[str, ...], algorithm: str
    ) -> list[ShownItem]:
        backends = self._backends_showing(
            item, enclosing=enclosing, algorithm=algorithm
        )
        body = [
            shown
            for body_list in html.numbered_lists_in(item)
            for shown in self._shown_items_in(
                body_list, enclosing=backends, algorithm=algorithm
            )
        ]
        return [ShownItem(item=item, backends=backends), *body]

    def _numbered_lines(
        self, shown_lines: Sequence[ShownItem], *, algorithm: str
    ) -> tuple[Line, ...]:
        counters = {backend: count(start=1) for backend in self.config.backends}
        return tuple(
            self._line_of(
                shown.item,
                numbers_by_backend={
                    backend: next(counters[backend]) for backend in shown.backends
                },
                algorithm=algorithm,
            )
            for shown in shown_lines
        )

    def _backends_showing(
        self, item: Element, *, enclosing: tuple[str, ...], algorithm: str
    ) -> tuple[str, ...]:
        backend = html.match_at_end_of_start(
            item, self.config.line_marks, group="backend"
        )
        if backend == "":
            return enclosing
        line = html.starting_text_of(item)
        if backend not in self.config.backends:
            raise AlgorithmError(
                f"Expected the backend of the line '{line}' of the algorithm "
                f"'{algorithm}' to be one of {', '.join(self.config.backends)}, but the "
                f"backend is '{backend}'."
            )
        if backend not in enclosing:
            raise AlgorithmError(
                f"Expected the line '{line}' of the algorithm '{algorithm}' to have the "
                f"backend of the enclosing line, {', '.join(enclosing)}, but the line has "
                f"the backend {backend}."
            )
        return (backend,)

    def _line_of(
        self, item: Element, *, numbers_by_backend: Mapping[str, int], algorithm: str
    ) -> Line:
        line_id = html.match_at_end_of_start(item, self.config.line_marks, group="id")
        prefix = self.config.line_prefix
        if line_id != "" and not line_id.startswith(prefix):
            raise AlgorithmError(
                f"Expected the ID of the line '{html.starting_text_of(item)}' of the "
                f"algorithm '{algorithm}' to start with '{prefix}', but the ID is "
                f"'{line_id}'."
            )
        return Line(item=item, numbers_by_backend=numbers_by_backend, id=line_id)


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
