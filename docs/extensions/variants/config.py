from dataclasses import dataclass


@dataclass(frozen=True)
class VariantsConfig:
    """
    Attributes:
        tag: Tag of the HTML element of a variants block.
    """

    tag: str
