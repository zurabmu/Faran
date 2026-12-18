import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final

from markdown import Extension, Markdown
from markdown.preprocessors import Preprocessor
from pybtex.database import BibliographyData, parse_file

from docs.extensions.references import formatted_references

CITATION: Final = re.compile(r"\[@([^\]\s]+)\]")
BIBLIOGRAPHY_MARKER: Final = "\\bibliography"
FENCE: Final = re.compile(r"^\s*(```|~~~)")


class CitationError(Exception):
    """Raised when the citations of a page do not match the bibliography."""


class CitationExtension(Extension):
    """Replaces `[@key]` with a numbered link and `\\bibliography` with a reference list.

    The references are numbered in the order in which a page first cites each key.
    `CitationError` is raised when a page cites a key that the BibTeX file does not
    contain, cites without a `\\bibliography` line, or has the line without citing
    anything.
    """

    def __init__(self, *, bib_file: str) -> None:
        self.bib_file = bib_file
        super().__init__()

    def extendMarkdown(self, md: Markdown) -> None:
        bibliography = parse_file(Path(self.bib_file), bib_format="bibtex")
        md.preprocessors.register(
            CitationPreprocessor(md, bibliography), "citations", 30
        )


class CitationPreprocessor(Preprocessor):
    def __init__(self, md: Markdown, bibliography: BibliographyData) -> None:
        super().__init__(md)
        self.bibliography = bibliography

    def run(self, lines: list[str]) -> list[str]:
        keys = cited_keys(lines)
        self.verify_known(keys)
        verify_bibliography_marker(lines, keys)
        numbers = {key: number for number, key in enumerate(keys, start=1)}
        return list(self.replace_citations(lines, numbers))

    def verify_known(self, keys: Iterable[str]) -> None:
        for key in keys:
            if key not in self.bibliography.entries:
                raise CitationError(
                    f"Citation key '{key}' is not in the bibliography. "
                    f"Expected one of: {', '.join(sorted(self.bibliography.entries))}."
                )

    def replace_citations(
        self, lines: list[str], numbers: dict[str, int]
    ) -> Iterable[str]:
        for line, is_code in with_code_flags(lines):
            if is_code:
                yield line
            elif is_bibliography_marker(line):
                yield self.reference_list(numbers)
            else:
                yield CITATION.sub(lambda match: citation_link(match[1], numbers), line)

    def reference_list(self, numbers: dict[str, int]) -> str:
        keys = list(numbers)
        items = "".join(
            f'<li id="{reference_id(key)}">'
            f'<span class="faran-reference__label">[{numbers[key]}]</span>'
            f'<span class="faran-reference__text">{text}</span></li>'
            for key, text in zip(
                keys, formatted_references(self.bibliography, keys), strict=True
            )
        )
        return self.md.htmlStash.store(f'<ol class="faran-references">{items}</ol>')


def cited_keys(lines: list[str]) -> list[str]:
    keys: dict[str, None] = {}
    for line, is_code in with_code_flags(lines):
        if not is_code:
            keys.update((key, None) for key in CITATION.findall(line))
    return list(keys)


def verify_bibliography_marker(lines: Sequence[str], keys: Sequence[str]) -> None:
    has_marker = any(is_bibliography_marker(line) for line in lines)
    if keys and not has_marker:
        raise CitationError(
            f"Page cites {', '.join(keys)} but has no '{BIBLIOGRAPHY_MARKER}' line. "
            "Expected a line where the reference list goes."
        )
    if has_marker and not keys:
        raise CitationError(
            f"Page has a '{BIBLIOGRAPHY_MARKER}' line but cites nothing. "
            "Expected at least one [@key] citation."
        )


def is_bibliography_marker(line: str) -> bool:
    return line.strip() == BIBLIOGRAPHY_MARKER


def with_code_flags(lines: Iterable[str]) -> Iterable[tuple[str, bool]]:
    inside_fence = False
    for line in lines:
        is_fence = FENCE.match(line) is not None
        yield line, inside_fence or is_fence
        inside_fence = inside_fence != is_fence


def citation_link(key: str, numbers: dict[str, int]) -> str:
    link = f'<a class="faran-citation" href="#{reference_id(key)}">[{numbers[key]}]</a>'
    return f"<faran-citation>{link}</faran-citation>"


def reference_id(key: str) -> str:
    return f"reference-{key}"


def makeExtension(*, bib_file: str) -> CitationExtension:
    return CitationExtension(bib_file=bib_file)
