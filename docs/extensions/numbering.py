from collections.abc import Callable, Collection, Iterable
from typing import Final
from xml.etree.ElementTree import Element

from docs.extensions.html import Attributes, html

LABEL_ATTRIBUTE: Final = "number"

type MissingTarget = Callable[[str, Collection[str]], Exception]


class numbering:
    @staticmethod
    def labeled(label: str) -> Attributes:
        return {LABEL_ATTRIBUTE: label}

    @staticmethod
    def targets_in(root: Element, *, tag: str) -> list[Element]:
        return html.find_all(root, tag=tag, attributes=["id", LABEL_ATTRIBUTE])

    @staticmethod
    def write_references(
        root: Element,
        *,
        targets: Iterable[Element],
        linked_by: Callable[[str], bool],
        missing: MissingTarget,
    ) -> None:
        labels = labels_of(targets)
        for link in html.links_in(root):
            href = html.attribute(link, "href")
            if linked_by(href):
                write_reference(link, href=href, labels=labels, missing=missing)


def labels_of(targets: Iterable[Element]) -> dict[str, str]:
    return {
        f"#{html.attribute(target, 'id')}": html.attribute(target, LABEL_ATTRIBUTE)
        for target in targets
    }


def write_reference(
    link: Element, *, href: str, labels: dict[str, str], missing: MissingTarget
) -> None:
    if href not in labels:
        raise missing(href, list(labels))
    if html.is_empty(link):
        html.set_text(link, labels[href])
