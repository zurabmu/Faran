import re
from collections.abc import Collection, Mapping, Sequence
from html import escape
from itertools import takewhile
from types import MappingProxyType
from typing import Final
from xml.etree.ElementTree import Element, SubElement

NO_ATTRIBUTES: Final[Mapping[str, str]] = MappingProxyType({})
MATH_CLASS: Final = "arithmatex"
BLOCK_TAGS: Final = frozenset({"p", "ol", "ul", "div", "pre", "blockquote", "table"})
HEADING_TAGS: Final = {f"h{level}": level for level in range(1, 7)}
KINDS: Final = {"ol": "numbered list", "ul": "bulleted list"}
CLASS_ATTRIBUTE: Final = re.compile(r'class="([^"]*)"')


class html:
    @staticmethod
    def add_child(
        parent: Element,
        *,
        tag: str,
        attributes: Mapping[str, str] = NO_ATTRIBUTES,
        text: str = "",
    ) -> Element:
        child = SubElement(parent, tag, dict(attributes))
        if text != "":
            child.text = text
        return child

    @staticmethod
    def wrap(
        parent: Element,
        child: Element,
        *,
        tag: str,
        attributes: Mapping[str, str] = NO_ATTRIBUTES,
    ) -> Element:
        wrapper = Element(tag, dict(attributes))
        parent.insert(list(parent).index(child), wrapper)
        parent.remove(child)
        wrapper.append(child)
        return wrapper

    @staticmethod
    def move_to_start(parent: Element, child: Element) -> None:
        parent.remove(child)
        parent.insert(0, child)

    @staticmethod
    def tag_of(element: Element) -> str:
        return element.tag

    @staticmethod
    def attribute(element: Element, name: str) -> str:
        return element.attrib[name]

    @staticmethod
    def set_attribute(element: Element, name: str, value: str) -> None:
        element.set(name, value)

    @staticmethod
    def set_boolean_attribute(element: Element, name: str) -> None:
        element.set(name, "")

    @staticmethod
    def place_in_slot(child: Element, slot: str) -> None:
        child.set("slot", slot)

    @staticmethod
    def children_in_slot(element: Element, slot: str) -> list[Element]:
        return [child for child in element if child.get("slot") == slot]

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
    def append_children(parent: Element, children: Sequence[Element]) -> None:
        parent.extend(children)

    @staticmethod
    def remove_children(element: Element, children: Sequence[Element]) -> None:
        for child in children:
            element.remove(child)

    @staticmethod
    def detach_children(element: Element) -> list[Element]:
        children = html.children_of(element)
        html.remove_children(element, children)
        return children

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
        return element.findall("ul")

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
    def contains_only_emphasis(paragraph: Element) -> bool:
        return (
            len(paragraph) == 1
            and paragraph[0].tag == "em"
            and is_blank(paragraph.text)
            and is_blank(paragraph[0].tail)
        )

    @staticmethod
    def text_of(element: Element) -> str:
        return "".join(element.itertext())

    @staticmethod
    def set_text(element: Element, text: str) -> None:
        html.remove_children(element, html.children_of(element))
        element.text = text

    @staticmethod
    def is_empty(element: Element) -> bool:
        return is_blank(element.text) and len(element) == 0

    @staticmethod
    def trailing_text(element: Element) -> str:
        return (element[-1].tail if len(element) > 0 else element.text) or ""

    @staticmethod
    def replace_trailing_text(element: Element, text: str) -> None:
        if len(element) > 0:
            element[-1].tail = text
        else:
            element.text = text

    @staticmethod
    def is_math(element: Element) -> bool:
        return MATH_CLASS in element.get("class", "").split()

    @staticmethod
    def starts_with_math(element: Element) -> bool:
        return is_blank(element.text) and len(element) > 0 and html.is_math(element[0])

    @staticmethod
    def render(
        tag: str, *, attributes: Mapping[str, str] = NO_ATTRIBUTES, inner_html: str = ""
    ) -> str:
        rendered_attributes = "".join(
            f' {name}="{escape(value)}"' for name, value in attributes.items()
        )
        return f"<{tag}{rendered_attributes}>{inner_html}</{tag}>"

    @staticmethod
    def escaped(text: str) -> str:
        return escape(text)

    @staticmethod
    def fragment_has_class(fragment: str, name: str) -> bool:
        return any(
            name in classes.split() for classes in CLASS_ATTRIBUTE.findall(fragment)
        )


def is_blank(text: str | None) -> bool:
    return (text or "").strip() == ""


def outline_entry(child: Element) -> str:
    if child.tag == "p":
        return html.text_of(child).strip()
    return KINDS.get(child.tag, child.tag)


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
