from typing import Protocol
from dataclasses import dataclass

from faran.types import JaxState, JaxStateBatch, JaxPathParameters


class JaxMpccState(Protocol):
    @property
    def virtual(self) -> JaxState:
        """Returns the virtual state, which holds the path parameter."""
        ...


class JaxMpccStateBatch(Protocol):
    @property
    def virtual(self) -> JaxStateBatch:
        """Returns the virtual states, which hold the path parameters."""
        ...


@dataclass(frozen=True)
class JaxMpccPathParameterExtractor:
    """Extracts the path parameters of the augmented states of an MPCC planner."""

    def __call__(self, states: JaxMpccStateBatch, /) -> JaxPathParameters:
        return JaxPathParameters(states.virtual.array[:, 0, :])

    def of_state(self, state: JaxMpccState, /) -> float:
        """Returns the path parameter of a single state."""
        return float(state.virtual.array[0])
