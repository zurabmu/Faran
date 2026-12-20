from collections.abc import Collection
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.equation.config import EquationConfig
from docs.extensions.html import html


class EquationError(Exception):
    """Raised when an equation block or a reference to an equation is invalid."""


@dataclass(frozen=True)
class Content:
    """The content of an equation block."""

    formula: Element
    symbol_lists: tuple[Element, ...]
    other_content: tuple[Element, ...]


@dataclass(frozen=True)
class EquationParser:
    """Reads equation blocks and the references to equations."""

    config: EquationConfig

    def content(self, block: Element, *, equation: str) -> Content:
        """Reads `block` after inline processing. Raises `EquationError` unless `block`
        contains exactly one display formula, or when an item of a list of symbols does
        not start with inline math."""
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

    def equations_in(self, root: Element) -> list[Element]:
        """Returns the elements of the equation blocks in `root`, in page order."""
        return html.find_all(root, tag=self.config.tag)

    def is_reference(self, href: str) -> bool:
        """Returns whether `href` links to an equation."""
        return f"#{self.config.id_prefix}" in href

    def missing_target(self, href: str, available: Collection[str]) -> EquationError:
        """Returns the error for a reference whose target is not one of the IDs in
        `available`."""
        return EquationError(
            f"Expected the equation reference '{href}' to link to an equation on the "
            f"same page, but the page has only {', '.join(available) or 'no equations'}."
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
