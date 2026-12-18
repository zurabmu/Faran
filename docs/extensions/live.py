from xml.etree.ElementTree import Element

from markdown import Markdown
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block, type_boolean

from docs.extensions.html import html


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
    OPTIONS = {"still": (False, type_boolean)}

    def on_markdown(self) -> str:
        return "block"

    def on_create(self, parent: Element) -> Element:
        return element.create(
            parent, caption=self.argument, still=self.options["still"]
        )


class LiveExtension(BlocksExtension):
    """Adds the `/// live` block."""

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        block_mgr.register(LiveBlock, self.getConfigs())


class element:
    @staticmethod
    def create(parent: Element, *, caption: str, still: bool) -> Element:
        live = html.add_child(parent, tag="faran-live", attributes={"caption": caption})
        if still:
            html.set_boolean_attribute(live, "still")
        return live


def makeExtension() -> LiveExtension:
    return LiveExtension()
