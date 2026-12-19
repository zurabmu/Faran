from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.header import header
from docs.extensions.html import NewElement, html


class ReplayOptions(msgspec.Struct, frozen=True):
    recording: str = ""
    notebook: str = ""


class ReplayError(Exception):
    """Raised when a replay block lacks a recording, a notebook or a code block."""


class ReplayBlock(Block):
    """A replay of a recorded example run, with the code of the example in a panel.

    Write `/// replay | <caption>` around the code block of the example. The option
    `recording` is the name of the recording file without the extension, and `notebook`
    is the name of the notebook that runs the example on Binder:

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
    OPTIONS = header.options_spec(ReplayOptions)

    @property
    def caption(self) -> str:
        return header.argument_of(self)

    def on_create(self, parent: Element) -> Element:
        options = header.options_of(self, ReplayOptions)
        verify_has_option(options.recording, option="recording", replay=self.caption)
        verify_has_option(options.notebook, option="notebook", replay=self.caption)
        return html.add(
            parent,
            element.replay(
                caption=self.caption,
                recording=options.recording,
                notebook=options.notebook,
            ),
        )

    def on_add(self, block: Element) -> Element:
        return element.source_of(block)

    def on_end(self, block: Element) -> None:
        if not html.has_children(element.source_of(block)):
            raise ReplayError(
                f"Expected the replay '{self.caption}' to contain the code block of the "
                "example, but the replay is empty."
            )


class ReplayExtension(BlocksExtension):
    """Adds the `/// replay` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(ReplayBlock, self.getConfigs())


def verify_has_option(value: str, *, option: str, replay: str) -> None:
    if value == "":
        raise ReplayError(
            f"Expected the replay '{replay}' to have the option '{option}', but the "
            "replay has none."
        )


class element:
    @staticmethod
    def replay(*, caption: str, recording: str, notebook: str) -> NewElement:
        return NewElement(
            "faran-replay",
            attributes={
                "caption": caption,
                "recording": recording,
                "notebook": notebook,
            },
            children=[NewElement("div", slot="source")],
        )

    @staticmethod
    def source_of(replay: Element) -> Element:
        return html.child_in_slot(replay, "source")


def makeExtension() -> ReplayExtension:
    return ReplayExtension()
