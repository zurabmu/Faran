from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.header import header
from docs.extensions.html import html
from docs.extensions.replay.generator import generate
from docs.extensions.replay.parser import parse


class ReplayOptions(msgspec.Struct, frozen=True):
    recording: str = ""
    notebook: str = ""


class ReplayBlock(Block):
    """A replay of a recorded example run, with the code of the example in a panel.

    Write `/// replay | <caption>` around the code block of the example. Set the option
    `recording` to the name of the recording file without the extension. The option
    `notebook` names the notebook that runs the example on Binder:

        /// replay | Collision avoidance
            recording: doc-static-obstacles
            notebook: 03_collision_avoidance

        ```python title="03_collision_avoidance.py"
        --8<-- "docs/examples/03_collision_avoidance.py"
        ```

        ///
    """

    NAME = "replay"
    ARGUMENT = True
    OPTIONS = header.declared_options(ReplayOptions)

    @property
    def caption(self) -> str:
        return header.argument_of(self)

    def on_create(self, parent: Element) -> Element:
        options = header.options_of(self, ReplayOptions)
        replay = parse.header(
            self.caption, recording=options.recording, notebook=options.notebook
        )
        return html.add(parent, generate.replay(replay))

    def on_add(self, block: Element) -> Element:
        return parse.source_of(block)

    def on_end(self, block: Element) -> None:
        parse.verify_source(parse.source_of(block), replay=self.caption)


class ReplayExtension(BlocksExtension):
    """Adds the `/// replay` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(ReplayBlock, self.getConfigs())


def makeExtension() -> ReplayExtension:
    return ReplayExtension()
