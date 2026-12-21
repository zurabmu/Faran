from typing import Final, cast

from markdown import Extension, Markdown
from markdown.postprocessors import Postprocessor

from docs.extensions.contents.reader import ContentsReader, ContentsEntry

read: Final = ContentsReader(api_class="doc-symbol-heading", title_level=1)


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
        entries = toc_entries_of(self.md)
        entries[:] = read.entries(entries)
        return text


def toc_entries_of(md: Markdown) -> list[ContentsEntry]:
    # Python-Markdown declares no type for the entries that the toc extension stores.
    return cast(list[ContentsEntry], vars(md)["toc_tokens"])


def makeExtension() -> ContentsExtension:
    return ContentsExtension()
