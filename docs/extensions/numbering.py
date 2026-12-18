from collections.abc import Callable, Collection, Iterable
from xml.etree.ElementTree import Element

from docs.extensions.html import html

type MissingTarget = Callable[[str, Collection[str]], Exception]


class numbering:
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
        f"#{html.attribute(target, 'id')}": html.attribute(target, "number")
        for target in targets
    }


def write_reference(
    link: Element, *, href: str, labels: dict[str, str], missing: MissingTarget
) -> None:
    if href not in labels:
        raise missing(href, list(labels))
    if html.is_empty(link):
        html.set_text(link, labels[href])
