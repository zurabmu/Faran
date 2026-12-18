from collections.abc import Iterable
from xml.etree.ElementTree import Element

from docs.extensions.html import html


class numbering:
    @staticmethod
    def labels_of(targets: Iterable[Element]) -> dict[str, str]:
        return {
            f"#{html.attribute(target, 'id')}": html.attribute(target, "number")
            for target in targets
        }
