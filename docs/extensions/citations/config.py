from dataclasses import dataclass


@dataclass(frozen=True)
class CitationConfig:
    """Syntax and HTML names of citations.

    Attributes:
        tag: Tag of the HTML element of a citation.
        reference_prefix: Start of the ID of each entry in the reference list, which is
            followed by the key of the entry.
        bibliography_marker: Text of the paragraph that is replaced with the reference
            list.
    """

    tag: str
    reference_prefix: str
    bibliography_marker: str
