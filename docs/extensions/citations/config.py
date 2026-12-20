from dataclasses import dataclass


@dataclass(frozen=True)
class CitationConfig:
    """The names in the Markdown and the HTML of citations. `tag` is the tag of the
    element of a citation, and a paragraph that contains only `bibliography_marker` is
    replaced with the reference list."""

    tag: str
    reference_prefix: str
    bibliography_marker: str
