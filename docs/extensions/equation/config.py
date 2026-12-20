from dataclasses import dataclass


@dataclass(frozen=True)
class EquationConfig:
    """The names in the Markdown and the HTML of equation blocks. `tag` is the tag of
    the element of an equation block."""

    tag: str
    id_prefix: str
