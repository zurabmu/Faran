from typing import Final
from xml.etree.ElementTree import Element

import msgspec
from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor

from docs.extensions.block import TypedBlock
from docs.extensions.html import html
from docs.extensions.live.generator import LiveGenerator

generate: Final = LiveGenerator()


class LiveOptions(msgspec.Struct, frozen=True):
    still: bool = False


class LiveBlock(TypedBlock[LiveOptions]):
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

    @property
    def caption(self) -> str:
        return self.argument

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        live = generate.live(caption=self.caption, still=self.typed_options.still)
        return html.add(parent, live)


class LiveExtension(BlocksExtension):
    """Adds the `/// live` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(LiveBlock, self.getConfigs())


def makeExtension() -> LiveExtension:
    return LiveExtension()
