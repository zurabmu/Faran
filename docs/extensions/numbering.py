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
    def labeled_by_backend(labels_by_backend: Mapping[str, str]) -> Attributes:
        return {
            f"{LABEL_ATTRIBUTE}-{backend.lower()}": label
            for backend, label in labels_by_backend.items()
        }

    @staticmethod
    def empty_references(
        links: Iterable[Element],
        *,
        numbers_by_target: Mapping[str, int],
        linked_by: Callable[[str], bool],
        missing: MissingTarget,
    ) -> tuple[Reference, ...]:
        numbers_by_href = {
            f"#{target}": number for target, number in numbers_by_target.items()
        }
        return tuple(
            reference_of(link, numbers_by_href=numbers_by_href, missing=missing)
            for link in links
            if html.is_empty(link) and linked_by(html.attribute(link, "href"))
        )


def reference_of(
    link: Element, *, numbers_by_href: Mapping[str, int], missing: MissingTarget
) -> Reference:
    href = html.attribute(link, "href")
    if href not in numbers_by_href:
        raise missing(href, list(numbers_by_href))
    return Reference(link=link, number=numbers_by_href[href])
