import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from html import escape
from itertools import dropwhile, takewhile
from types import MappingProxyType
from typing import Final
from xml.etree.ElementTree import Element, fromstring

from markdown.serializers import to_html_string

type Attributes = Mapping[str, str | bool]
type Child = NewElement | Slotted | Element

NO_ATTRIBUTES: Final[Mapping[str, str]] = MappingProxyType({})
SLOT_ATTRIBUTE: Final = "slot"
FRAGMENT_TAG: Final = "fragment"
MATH_CLASS: Final = "arithmatex"
BLOCK_TAGS: Final = frozenset({"p", "ol", "ul", "div", "pre", "blockquote", "table"})
HEADING_TAGS: Final = {f"h{level}": level for level in range(1, 7)}
KINDS: Final = {"ol": "numbered list", "ul": "bulleted list"}
CLASS_ATTRIBUTE: Final = re.compile(r'class="([^"]*)"')


@dataclass(frozen=True)
class NewElement:
    tag: str
    _: KW_ONLY
    slot: str = ""
    attributes: Attributes = NO_ATTRIBUTES
    text: str = ""
    inner_html: str = ""
    children: Sequence[Child] = ()

    def build(self) -> Element:
        slot = {SLOT_ATTRIBUTE: self.slot} if self.slot != "" else {}
        element = Element(self.tag, slot | present_attributes(self.attributes))
        if self.text != "":
            element.text = self.text
        if self.inner_html != "":
            append_html(element, self.inner_html)
        element.extend(built(child) for child in self.children)
        return element


@dataclass(frozen=True)
class Slotted:
    element: Element
    _: KW_ONLY
    slot: str

    def build(self) -> Element:
        self.element.set(SLOT_ATTRIBUTE, self.slot)
        return self.element


class html:
    @staticmethod
    def create(new: NewElement) -> Element:
        return new.build()

    @staticmethod
    def add(parent: Element, child: NewElement) -> Element:
        created = child.build()
        parent.append(created)
        return created

    @staticmethod
    def replace_children(parent: Element, children: Sequence[Child]) -> None:
        replacements = [built(child) for child in children]
        remove_children(parent)
        parent.extend(replacements)

    @staticmethod
    def replace(root: Element, old: Element, *, new: NewElement) -> None:
        parent = parent_of(root, old)
        html.replace_children(
            parent, [new if child is old else child for child in parent]
        )

    @staticmethod
    def tag_of(element: Element) -> str:
        return element.tag

    @staticmethod
    def attribute(element: Element, name: str) -> str:
        return element.attrib[name]

    @staticmethod
    def set_attributes(element: Element, attributes: Attributes) -> None:
        for name, value in present_attributes(attributes).items():
            element.set(name, value)

    @staticmethod
    def children_in_slot(element: Element, slot: str) -> list[Element]:
        return [child for child in element if child.get(SLOT_ATTRIBUTE) == slot]

    @staticmethod
    def child_in_slot(element: Element, slot: str) -> Element:
        (child,) = html.children_in_slot(element, slot)
        return child

    @staticmethod
    def find_all(
        root: Element, *, tag: str, attributes: Sequence[str] = ()
    ) -> list[Element]:
        having_attributes = "".join(f"[@{name}]" for name in attributes)
        return list(root.iterfind(f".//{tag}{having_attributes}"))

    @staticmethod
    def links_in(root: Element) -> list[Element]:
        return html.find_all(root, tag="a", attributes=["href"])

    @staticmethod
    def children_of(element: Element) -> list[Element]:
        return list(element)

    @staticmethod
    def has_children(element: Element) -> bool:
        return len(element) > 0

    @staticmethod
    def outline_of(element: Element) -> list[str]:
        return [outline_entry(child) for child in element]

    @staticmethod
    def items_of(list_element: Element) -> list[Element]:
        return list_element.findall("li")

    @staticmethod
    def numbered_lists_in(element: Element) -> list[Element]:
        return element.findall("ol")

    @staticmethod
    def bulleted_lists_in(element: Element) -> list[Element]:
        return [child for child in element if html.is_bulleted_list(child)]

    @staticmethod
    def is_bulleted_list(element: Element) -> bool:
        return element.tag == "ul"

    @staticmethod
    def is_heading(element: Element, *, levels: Collection[int]) -> bool:
        return HEADING_TAGS.get(element.tag, 0) in levels

    @staticmethod
    def is_thematic_break(element: Element) -> bool:
        return element.tag == "hr"

    @staticmethod
    def ensure_paragraph_at_start(item: Element) -> Element:
        if not starts_with_paragraph(item):
            wrap_inline_start_in_paragraph(item)
        return item[0]

    @staticmethod
    def starts_with_only_emphasis(item: Element) -> bool:
        container, elements = inline_start_of(item)
        return (
            len(elements) == 1
            and elements[0].tag == "em"
            and is_blank(container.text)
            and is_blank(elements[0].tail)
        )

    @staticmethod
    def starting_text_of(item: Element) -> str:
        container, elements = inline_start_of(item)
        return (container.text or "") + "".join(
            html.text_of(element) + (element.tail or "") for element in elements
        )

    @staticmethod
    def match_at_end_of_start(
        item: Element, pattern: re.Pattern[str], *, group: str
    ) -> str:
        found = pattern.search(end_of_start_of(item))
        return "" if found is None else found[group]

    @staticmethod
    def remove_at_end_of_start(item: Element, pattern: re.Pattern[str]) -> None:
        replace_end_of_start(item, pattern.sub("", end_of_start_of(item), count=1))

    @staticmethod
    def outline_after_start(item: Element) -> list[str]:
        return [outline_entry(child) for child in blocks_after_start_of(item)]

    @staticmethod
    def items_in_order(list_element: Element) -> list[Element]:
        return [
            descendant
            for item in html.items_of(list_element)
            for descendant in [item, *items_below(item)]
        ]

    @staticmethod
    def text_of(element: Element) -> str:
        return "".join(element.itertext())

    @staticmethod
    def set_text(element: Element, text: str) -> None:
        remove_children(element)
        element.text = text

    @staticmethod
    def is_empty(element: Element) -> bool:
        return is_blank(element.text) and len(element) == 0

    @staticmethod
    def is_math(element: Element) -> bool:
        return MATH_CLASS in element.get("class", "").split()

    @staticmethod
    def starts_with_math(element: Element) -> bool:
        return is_blank(element.text) and len(element) > 0 and html.is_math(element[0])

    @staticmethod
    def rendered(new: NewElement) -> str:
        return to_html_string(new.build())

    @staticmethod
    def escaped(text: str) -> str:
        return escape(text)

    @staticmethod
    def fragment_has_class(fragment: str, name: str) -> bool:
        return any(
            name in classes.split() for classes in CLASS_ATTRIBUTE.findall(fragment)
        )


def built(child: Child) -> Element:
    return child if isinstance(child, Element) else child.build()


def append_html(element: Element, inner_html: str) -> None:
    fragment = fromstring(f"<{FRAGMENT_TAG}>{inner_html}</{FRAGMENT_TAG}>")
    element.text = (element.text or "") + (fragment.text or "")
    element.extend(fragment)


def parent_of(root: Element, child: Element) -> Element:
    (parent,) = [
        candidate
        for candidate in root.iter()
        if any(candidate_child is child for candidate_child in candidate)
    ]
    return parent


def remove_children(element: Element) -> None:
    for child in list(element):
        element.remove(child)


def present_attributes(attributes: Attributes) -> dict[str, str]:
    return {
        name: attribute_value(value)
        for name, value in attributes.items()
        if value is not False
    }


def attribute_value(value: str | bool) -> str:
    return value if isinstance(value, str) else ""


def is_blank(text: str | None) -> bool:
    return (text or "").strip() == ""


def outline_entry(child: Element) -> str:
    if child.tag == "p":
        return html.text_of(child).strip()
    return KINDS.get(child.tag, child.tag)


def inline_start_of(item: Element) -> tuple[Element, list[Element]]:
    if starts_with_paragraph(item):
        paragraph = item[0]
        return paragraph, list(paragraph)
    return item, list(takewhile(is_inline, item))


def end_of_start_of(item: Element) -> str:
    container, elements = inline_start_of(item)
    return (elements[-1].tail if len(elements) > 0 else container.text) or ""


def replace_end_of_start(item: Element, text: str) -> None:
    container, elements = inline_start_of(item)
    if len(elements) > 0:
        elements[-1].tail = text
    else:
        container.text = text


def blocks_after_start_of(item: Element) -> list[Element]:
    if starts_with_paragraph(item):
        return list(item)[1:]
    return list(dropwhile(is_inline, item))


def items_below(item: Element) -> list[Element]:
    return [
        descendant
        for nested in html.numbered_lists_in(item)
        for descendant in html.items_in_order(nested)
    ]


def starts_with_paragraph(item: Element) -> bool:
    return is_blank(item.text) and len(item) > 0 and item[0].tag == "p"


def wrap_inline_start_in_paragraph(item: Element) -> None:
    paragraph = Element("p")
    paragraph.text, item.text = item.text, None
    for child in list(takewhile(is_inline, item)):
        item.remove(child)
        paragraph.append(child)
    item.insert(0, paragraph)


def is_inline(element: Element) -> bool:
    return element.tag not in BLOCK_TAGS
