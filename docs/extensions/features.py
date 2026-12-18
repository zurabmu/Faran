from enum import StrEnum
from pathlib import Path
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import html


class Status(StrEnum):
    AVAILABLE = "available"
    PLANNED = "planned"


class FeatureLink(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    text: str
    href: str


class Feature(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    status: Status
    description: str
    links: list[FeatureLink] = []


class Area(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    features: list[Feature]


class FeaturesFile(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    areas: list[Area]


class FeaturesError(Exception):
    """Raised when the features file does not match the expected structure."""


class FeaturesBlock(Block):
    """The features of the library, one lane per area, read from the features file.

    Written as an empty `/// features` block. Each area is shown as a level 2 heading,
    followed by the features of the area in order, with the available features first. Links
    in the file are relative to the page that contains the block.
    """

    NAME = "features"

    def on_create(self, parent: Element) -> Element:
        features = element.create(parent)
        for area in read_areas(Path(self.config["data_file"])):
            element.add_area(features, area)
        return features


class FeaturesExtension(BlocksExtension):
    """Adds the `/// features` block."""

    def __init__(self, *, data_file: str) -> None:
        self.data_file = data_file
        super().__init__()

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(FeaturesBlock, {"data_file": self.data_file})


def read_areas(path: Path) -> list[Area]:
    try:
        return msgspec.yaml.decode(path.read_bytes(), type=FeaturesFile).areas
    except msgspec.ValidationError as error:
        raise FeaturesError(
            f"Expected the features file '{path}' to match the features structure, "
            f"but found: {error}."
        ) from error


def in_status_order(features: list[Feature]) -> list[Feature]:
    return sorted(features, key=lambda feature: list(Status).index(feature.status))


class element:
    @staticmethod
    def create(parent: Element) -> Element:
        return html.add_child(parent, tag="div", attributes={"class": "faran-features"})

    @staticmethod
    def add_area(features: Element, area: Area) -> None:
        section = html.add_child(
            features, tag="section", attributes={"class": "faran-features__area"}
        )
        html.add_child(section, tag="h2", text=area.name)
        lane = html.add_child(
            section, tag="ol", attributes={"class": "faran-features__lane"}
        )
        for feature in in_status_order(area.features):
            element.add_feature(lane, feature)

    @staticmethod
    def add_feature(lane: Element, feature: Feature) -> None:
        item = html.add_child(
            lane,
            tag="li",
            attributes={"class": f"faran-feature faran-feature--{feature.status}"},
        )
        element.add_name(item, feature)
        element.add_description(item, feature)
        element.add_links(item, feature.links)

    @staticmethod
    def add_name(item: Element, feature: Feature) -> None:
        name = html.add_child(
            item,
            tag="p",
            attributes={"class": "faran-feature__name"},
            text=feature.name,
        )
        is_planned = feature.status is Status.PLANNED
        if is_planned:
            html.add_child(
                name,
                tag="span",
                attributes={"class": "faran-feature__status"},
                text="Planned",
            )

    @staticmethod
    def add_description(item: Element, feature: Feature) -> None:
        html.add_child(
            item,
            tag="p",
            attributes={"class": "faran-feature__description"},
            text=feature.description,
        )

    @staticmethod
    def add_links(item: Element, links: list[FeatureLink]) -> None:
        if not links:
            return
        paragraph = html.add_child(
            item, tag="p", attributes={"class": "faran-feature__links"}
        )
        for link in links:
            html.add_child(
                paragraph, tag="a", attributes={"href": link.href}, text=link.text
            )


def makeExtension(*, data_file: str) -> FeaturesExtension:
    return FeaturesExtension(data_file=data_file)
