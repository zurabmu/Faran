from collections.abc import Sequence
from textwrap import dedent
from xml.etree.ElementTree import Element, fromstring

from docs.extensions import CitationProcessor
from markdown import Extension, Markdown
from markdown.extensions.toc import TocExtension
from pymdownx.blocks import BlocksExtension, BlocksProcessor
from pymdownx.blocks.block import Block


class docsite:
    @staticmethod
    def content(markdown: str) -> Element:
        return converted(markdown, extensions=[])

    @staticmethod
    def page(markdown: str, *, blocks: Sequence[type[Block]]) -> Element:
        return converted(markdown, extensions=[BlocksOf(blocks), TocExtension()])

    @staticmethod
    def cited(markdown: str) -> Element:
        return converted(markdown, extensions=[Citations()])


class BlocksOf(BlocksExtension):
    def __init__(self, blocks: Sequence[type[Block]]) -> None:
        self.blocks = blocks
        super().__init__()

    def extendMarkdownBlocks(self, md: Markdown, block_mgr: BlocksProcessor) -> None:
        for block in self.blocks:
            block_mgr.register(block, {})


class Citations(Extension):
    def extendMarkdown(self, md: Markdown) -> None:
        md.inlinePatterns.register(CitationProcessor(md), "citations", 175)


def converted(markdown: str, *, extensions: Sequence[Extension]) -> Element:
    html = Markdown(
        extensions=[*extensions, "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    ).convert(dedent(markdown).strip())
    return fromstring(f"<div>{html}</div>")
