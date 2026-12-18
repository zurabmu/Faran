from collections.abc import Iterable
from xml.etree.ElementTree import Element


class numbering:
    @staticmethod
    def labels_of(targets: Iterable[Element]) -> dict[str, str]:
        return {
            f"#{target.attrib['id']}": target.attrib["number"] for target in targets
        }
