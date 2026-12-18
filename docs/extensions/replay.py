from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block, type_string

from docs.extensions.html import NewElement, html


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
    OPTIONS = {"recording": ("", type_string), "notebook": ("", type_string)}

    def on_create(self, parent: Element) -> Element:
        for option in ("recording", "notebook"):
            if self.options[option] == "":
                raise ReplayError(
                    f"Expected the replay '{self.argument}' to have the option "
                    f"'{option}', but the replay has none."
                )
        return element.create(
            parent,
            caption=self.argument,
            recording=self.options["recording"],
            notebook=self.options["notebook"],
        )

    def on_add(self, block: Element) -> Element:
        return element.source_of(block)

    def on_end(self, block: Element) -> None:
        if not html.has_children(element.source_of(block)):
            raise ReplayError(
                f"Expected the replay '{self.argument}' to contain the code block of the "
                "example, but the replay is empty."
            )


class ReplayExtension(BlocksExtension):
    """Adds the `/// replay` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(ReplayBlock, self.getConfigs())


class element:
    @staticmethod
    def create(
        parent: Element, *, caption: str, recording: str, notebook: str
    ) -> Element:
        return html.add(
            parent,
            NewElement(
                "faran-replay",
                attributes={
                    "caption": caption,
                    "recording": recording,
                    "notebook": notebook,
                },
                children=[NewElement("div", slot="source")],
            ),
        )

    @staticmethod
    def source_of(replay: Element) -> Element:
        return html.child_in_slot(replay, "source")


def makeExtension() -> ReplayExtension:
    return ReplayExtension()
