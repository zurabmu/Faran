from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block

from docs.extensions.header import header
from docs.extensions.html import NewElement, html


class LiveOptions(msgspec.Struct, frozen=True):
    still: bool = False


class LiveBlock(Block):
    """A live snippet: a code block that readers can edit and run in the browser.

    Write `/// live | <caption>` around one code block. Add the option `still: true`
    when the code draws a single frame, so that the preview has no playback controls:

        /// live | Gaussian rollouts
            still: true

        ```python
        --8<-- "docs/snippets/gaussian.py"
        ```

        ///
    """

    NAME = "live"
    ARGUMENT = True
    OPTIONS = header.options_spec(LiveOptions)

    @property
    def caption(self) -> str:
        return header.argument_of(self)

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        still = header.options_of(self, LiveOptions).still
        return html.add(parent, element.live(caption=self.caption, still=still))


class LiveExtension(BlocksExtension):
    """Adds the `/// live` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(LiveBlock, self.getConfigs())


class element:
    @staticmethod
    def live(*, caption: str, still: bool) -> NewElement:
        return NewElement("faran-live", attributes={"caption": caption, "still": still})


def makeExtension() -> LiveExtension:
    return LiveExtension()
