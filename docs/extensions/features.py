from enum import StrEnum
from pathlib import Path
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.html import NewElement, html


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


class FeaturesConfig(msgspec.Struct, frozen=True):
    data_file: str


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
        config = msgspec.convert(self.config, FeaturesConfig)
        areas = read_areas(Path(config.data_file))
        return html.add(parent, element.features(areas))


class FeaturesExtension(BlocksExtension):
    """Adds the `/// features` block."""

    def __init__(self, *, data_file: str) -> None:
        self.data_file = data_file
        super().__init__()

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        config = FeaturesConfig(data_file=self.data_file)
        block_mgr.register(FeaturesBlock, msgspec.to_builtins(config))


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
    def features(areas: list[Area]) -> NewElement:
        return NewElement(
            "div",
            attributes={"class": "faran-features"},
            children=[element.area(area) for area in areas],
        )

    @staticmethod
    def area(area: Area) -> NewElement:
        lane = NewElement(
            "ol",
            attributes={"class": "faran-features__lane"},
            children=[
                element.feature(feature) for feature in in_status_order(area.features)
            ],
        )
        return NewElement(
            "section",
            attributes={"class": "faran-features__area"},
            children=[NewElement("h2", text=area.name), lane],
        )

    @staticmethod
    def feature(feature: Feature) -> NewElement:
        return NewElement(
            "li",
            attributes={"class": f"faran-feature faran-feature--{feature.status}"},
            children=[
                element.name(feature),
                element.description(feature),
                *element.links(feature.links),
            ],
        )

    @staticmethod
    def name(feature: Feature) -> NewElement:
        is_planned = feature.status is Status.PLANNED
        status = NewElement(
            "span", attributes={"class": "faran-feature__status"}, text="Planned"
        )
        return NewElement(
            "p",
            attributes={"class": "faran-feature__name"},
            text=feature.name,
            children=[status] if is_planned else [],
        )

    @staticmethod
    def description(feature: Feature) -> NewElement:
        return NewElement(
            "p",
            attributes={"class": "faran-feature__description"},
            text=feature.description,
        )

    @staticmethod
    def links(links: list[FeatureLink]) -> list[NewElement]:
        if not links:
            return []
        anchors = [
            NewElement("a", attributes={"href": link.href}, text=link.text)
            for link in links
        ]
        return [
            NewElement(
                "p", attributes={"class": "faran-feature__links"}, children=anchors
            )
        ]


def makeExtension(*, data_file: str) -> FeaturesExtension:
    return FeaturesExtension(data_file=data_file)
