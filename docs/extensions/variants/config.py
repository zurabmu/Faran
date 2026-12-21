from dataclasses import dataclass


@dataclass(frozen=True)
class VariantsConfig:
    """HTML names of variants blocks.

    Attributes:
        tag: Tag of the HTML element of a variants block.
    """

    tag: str
