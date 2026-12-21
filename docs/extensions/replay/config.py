from dataclasses import dataclass


@dataclass(frozen=True)
class ReplayConfig:
    """HTML names of replay blocks.

    Attributes:
        source_slot: Slot of the replay element that contains the code of the example.
    """

    source_slot: str
