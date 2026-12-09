from typing import Protocol
from dataclasses import dataclass

from faran.types import NumPyState, NumPyStateBatch, NumPyPathParameters


class NumPyMpccState(Protocol):
    @property
    def virtual(self) -> NumPyState:
        """Returns the virtual state, which holds the path parameter."""
        ...


class NumPyMpccStateBatch(Protocol):
    @property
    def virtual(self) -> NumPyStateBatch:
        """Returns the virtual states, which hold the path parameters."""
        ...


@dataclass(frozen=True)
class NumPyMpccPathParameterExtractor:
    """Extracts the path parameters of the augmented states of an MPCC planner."""

    def __call__(self, states: NumPyMpccStateBatch, /) -> NumPyPathParameters:
        return NumPyPathParameters(states.virtual.array[:, 0, :])

    def of_state(self, state: NumPyMpccState, /) -> float:
        """Returns the path parameter of a single state."""
        return float(state.virtual.array[0])
