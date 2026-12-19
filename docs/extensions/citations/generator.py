from pybtex.database import BibliographyData

from docs.extensions.citations.parser import ELEMENT, REFERENCE_PREFIX
from docs.extensions.citations.references import formatted_references
from docs.extensions.html import NewElement


class generate:
    """Functions that return descriptions of the HTML of citations and reference
    lists."""

    @staticmethod
    def citation(key: str) -> NewElement:
        link = NewElement(
            "a", attributes={"class": "faran-citation", "href": f"#{reference_id(key)}"}
        )
        return NewElement(ELEMENT, children=[link])

    @staticmethod
    def label(number: int) -> str:
        """Returns the text of a link to the reference numbered `number`."""
        return f"[{number}]"

    @staticmethod
    def reference_list(
        numbers: dict[str, int], *, bibliography: BibliographyData
    ) -> NewElement:
        """Returns the reference list for the keys of `numbers`, with each entry of
        `bibliography` formatted in the IEEE style."""
        texts = formatted_references(bibliography, list(numbers))
        return NewElement(
            "ol",
            attributes={"class": "faran-references"},
            children=[
                reference(key, number=numbers[key], text=text)
                for key, text in zip(numbers, texts, strict=True)
            ],
        )


def reference(key: str, *, number: int, text: str) -> NewElement:
    label = NewElement(
        "span",
        attributes={"class": "faran-reference__label"},
        text=generate.label(number),
    )
    reference_text = NewElement(
        "span", attributes={"class": "faran-reference__text"}, inner_html=text
    )
    return NewElement(
        "li", attributes={"id": reference_id(key)}, children=[label, reference_text]
    )


def reference_id(key: str) -> str:
    return f"{REFERENCE_PREFIX}{key}"
