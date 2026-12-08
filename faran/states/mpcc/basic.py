from typing import Protocol
from dataclasses import dataclass

from faran.types import NumPyStateBatch, NumPyPathParameters, NumPyPathParameterSequence

import numpy as np


class NumPyMpccStateBatch(Protocol):
    @property
    def virtual(self) -> NumPyStateBatch:
        """Returns the virtual states, which hold the path parameters."""
        ...


class NumPyMpccStateSequence(Protocol):
    def batched(self) -> NumPyMpccStateBatch:
        """Returns the states as a batch with a single rollout."""
        ...


@dataclass(frozen=True)
class NumPyMpccPathParameterExtractor:
    """Extracts the path parameters of the augmented states of an MPCC planner."""

    def __call__(self, states: NumPyMpccStateBatch, /) -> NumPyPathParameters:
        return NumPyPathParameters(states.virtual.array[:, 0, :])

    def of_sequence(
        self, states: NumPyMpccStateSequence, /
    ) -> NumPyPathParameterSequence:
        """Returns the path parameter at each time step of a state sequence."""
        return NumPyPathParameterSequence.create(
            np.asarray(self(states.batched()))[:, 0]
        )
