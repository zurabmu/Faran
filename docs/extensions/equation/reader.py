from collections.abc import Collection, Sequence
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.equation.config import EquationConfig
from docs.extensions.html import html
from docs.extensions.numbering import Reference, numbering


class EquationError(Exception):
    pass


@dataclass(frozen=True)
class Content:
    formula: Element
    symbol_lists: tuple[Element, ...]
    other_content: tuple[Element, ...]


@dataclass(frozen=True)
class NumberedEquation:
    id: str
    block: Element
    number: int
    content: Content


@dataclass(frozen=True)
class EquationPage:
    equations: tuple[NumberedEquation, ...]
    references: tuple[Reference, ...]


@dataclass(frozen=True)
class EquationReader:
    config: EquationConfig

    def equations_in(self, root: Element) -> list[tuple[str, Element]]:
        return [
            (html.attribute(block, "id"), block)
            for block in html.find_all(root, tag=self.config.tag)
        ]

    def page(
        self, equations: Sequence[tuple[str, Element]], *, root: Element
    ) -> EquationPage:
        numbered = tuple(
            NumberedEquation(
                id=equation,
                block=block,
                number=number,
                content=content_of(block, equation=equation),
            )
            for number, (equation, block) in enumerate(equations, start=1)
        )
        references = numbering.references(
            html.links_in(root),
            targets={equation.id: equation.number for equation in numbered},
            linked_by=self._is_reference,
            missing=self._missing_target,
        )
        return EquationPage(equations=numbered, references=references)

    def _is_reference(self, href: str) -> bool:
        return f"#{self.config.id_prefix}" in href

    def _missing_target(self, href: str, available: Collection[str]) -> EquationError:
        return EquationError(
            f"Expected the equation reference '{href}' to link to an equation on the "
            f"same page, but the page has only {', '.join(available) or 'no equations'}."
        )


def content_of(block: Element, *, equation: str) -> Content:
    formula = formula_of(block, equation=equation)
    symbol_lists = tuple(html.bulleted_lists_in(block))
    for item in symbols_in(symbol_lists):
        verify_starts_with_symbol(item, equation=equation)
    other_content = tuple(
        child
        for child in html.children_of(block)
        if child is not formula and not html.is_bulleted_list(child)
    )
    return Content(
        formula=formula, symbol_lists=symbol_lists, other_content=other_content
    )


def formula_of(block: Element, *, equation: str) -> Element:
    formulas = [child for child in html.children_of(block) if html.is_math(child)]
    if len(formulas) != 1:
        raise EquationError(
            f"Expected the equation '{equation}' to contain one display formula, but "
            f"the equation contains {len(formulas)}."
        )
    (formula,) = formulas
    return formula


def symbols_in(symbol_lists: tuple[Element, ...]) -> list[Element]:
    return [item for symbol_list in symbol_lists for item in html.items_of(symbol_list)]


def verify_starts_with_symbol(item: Element, *, equation: str) -> None:
    if not html.starts_with_math(item):
        raise EquationError(
            f"Expected every item in the symbol list of the equation '{equation}' to "
            f"start with inline math, but one starts with '{html.text_of(item)[:40]}'."
        )
