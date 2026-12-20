from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.features.generator import FeaturesGenerator
from docs.extensions.features.parser import FeaturesParser
from docs.extensions.html import html

parse: Final = FeaturesParser()
generate: Final = FeaturesGenerator()


class FeaturesConfig(msgspec.Struct, frozen=True):
    data_file: str


class FeaturesBlock(Block):
    """The features of the library, one lane per area, read from the features file.

    Written as an empty `/// features` block. Each area is shown as a level 2 heading,
    followed by the features of the area in order, with the available features first. Links
    in the file are relative to the page that contains the block.
    """

    NAME = "features"

    def on_create(self, parent: Element) -> Element:
        config = msgspec.convert(self.config, FeaturesConfig)
        areas = parse.areas(Path(config.data_file))
        return html.add(parent, generate.features(areas))


class FeaturesExtension(BlocksExtension):
    """Adds the `/// features` block."""

    def __init__(self, *, data_file: str) -> None:
        self.data_file = data_file
        super().__init__()

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        config = FeaturesConfig(data_file=self.data_file)
        block_mgr.register(FeaturesBlock, msgspec.to_builtins(config))


def makeExtension(*, data_file: str) -> FeaturesExtension:
    return FeaturesExtension(data_file=data_file)
