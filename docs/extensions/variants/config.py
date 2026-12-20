from dataclasses import dataclass


@dataclass(frozen=True)
class VariantsConfig:
    """The names in the HTML of variants blocks. `tag` is the tag of the element of a
    variants block."""

    tag: str
