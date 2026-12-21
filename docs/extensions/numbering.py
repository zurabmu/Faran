from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Final
from xml.etree.ElementTree import Element

from docs.extensions.html import Attributes, html

LABEL_ATTRIBUTE: Final = "number"

type MissingTarget = Callable[[str, Collection[str]], Exception]


@dataclass(frozen=True)
class Reference:
    link: Element
    number: int


class numbering:
    @staticmethod
    def labeled(label: str) -> Attributes:
        return {LABEL_ATTRIBUTE: label}

    @staticmethod
    def labeled_per_variant(labels: Mapping[str, str]) -> Attributes:
        return {
            f"{LABEL_ATTRIBUTE}-{variant.lower()}": label
            for variant, label in labels.items()
        }

    @staticmethod
    def empty_references(
        links: Iterable[Element],
        *,
        targets: Mapping[str, int],
        linked_by: Callable[[str], bool],
        missing: MissingTarget,
    ) -> tuple[Reference, ...]:
        numbers = {f"#{target}": number for target, number in targets.items()}
        return tuple(
            reference_of(link, numbers=numbers, missing=missing)
            for link in links
            if html.is_empty(link) and linked_by(html.attribute(link, "href"))
        )


def reference_of(
    link: Element, *, numbers: Mapping[str, int], missing: MissingTarget
) -> Reference:
    href = html.attribute(link, "href")
    if href not in numbers:
        raise missing(href, list(numbers))
    return Reference(link=link, number=numbers[href])
