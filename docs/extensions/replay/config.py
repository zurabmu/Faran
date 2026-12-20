from dataclasses import dataclass


@dataclass(frozen=True)
class ReplayConfig:
    """The names in the HTML of replay blocks. `source_slot` is the slot that holds the
    code of the example."""

    source_slot: str
