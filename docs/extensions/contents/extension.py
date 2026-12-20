from typing import Final

from markdown import Extension, Markdown
from markdown.postprocessors import Postprocessor

from docs.extensions.contents.arrangement import ContentsArrangement
from docs.extensions.contents.parser import ContentsParser

parse: Final = ContentsParser(api_class="doc-symbol-heading")
arrange: Final = ContentsArrangement(parse, title_level=1)


class ContentsExtension(Extension):
    """Gives the table of contents the same structure as the site navigation.

    Each API entry that follows a section heading at the top level of the table of
    contents, or at the level directly below the page title, is a child of the entry of
    the heading.
    """

    def extendMarkdown(self, md: Markdown) -> None:
        md.postprocessors.register(ContentsPostprocessor(md), "faran_contents", 1)


class ContentsPostprocessor(Postprocessor):
    def run(self, text: str) -> str:
        entries = parse.entries(self.md)
        entries[:] = arrange.entries(entries)
        return text


def makeExtension() -> ContentsExtension:
    return ContentsExtension()
