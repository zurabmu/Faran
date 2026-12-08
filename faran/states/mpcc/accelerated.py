from typing import Protocol
from dataclasses import dataclass

from faran.types import JaxStateBatch, JaxPathParameters, JaxPathParameterSequence


class JaxMpccStateBatch(Protocol):
    @property
    def virtual(self) -> JaxStateBatch:
        """Returns the virtual states, which hold the path parameters."""
        ...


class JaxMpccStateSequence(Protocol):
    def batched(self) -> JaxMpccStateBatch:
        """Returns the states as a batch with a single rollout."""
        ...


@dataclass(frozen=True)
class JaxMpccPathParameterExtractor:
    """Extracts the path parameters of the augmented states of an MPCC planner."""

    def __call__(self, states: JaxMpccStateBatch, /) -> JaxPathParameters:
        return JaxPathParameters(states.virtual.array[:, 0, :])

    def of_sequence(self, states: JaxMpccStateSequence, /) -> JaxPathParameterSequence:
        """Returns the path parameter at each time step of a state sequence."""
        return JaxPathParameterSequence.create(self(states.batched()).array[:, 0])
