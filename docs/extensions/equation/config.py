from dataclasses import dataclass


@dataclass(frozen=True)
class EquationConfig:
    """Syntax and HTML names of equation blocks.

    Attributes:
        tag: Tag of the HTML element of an equation block.
        id_prefix: Start of the ID of every equation.
    """

    tag: str
    id_prefix: str
