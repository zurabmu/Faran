from typing import Protocol

from faran.types.array import Array
from faran.types.paths import NumPyPathParameters, NumPyPositions, NumPyHeadings
from faran.types.costs.common import PositionExtractor

from jaxtyping import Float


class NumPyPathParameterExtractor[StateBatchT](Protocol):
    def __call__(self, states: StateBatchT, /) -> NumPyPathParameters:
        """Extracts path parameters from a batch of states."""
        ...


class NumPyPathVelocityExtractor[InputBatchT](Protocol):
    def __call__(self, inputs: InputBatchT, /) -> Float[Array, "T M"]:
        """Extracts path velocities from a batch of control inputs."""
        ...


class NumPyPositionExtractor[StateBatchT](
    PositionExtractor[StateBatchT, NumPyPositions], Protocol
): ...


class NumPyHeadingExtractor[StateBatchT](Protocol):
    def __call__(self, states: StateBatchT, /) -> NumPyHeadings:
        """Extracts heading angles from a batch of states."""
        ...


class NumPyPlanarFrameExtractor[StateBatchT](Protocol):
    def poses(self, states: StateBatchT, /) -> Float[Array, "T 3 M"]:
        """Extracts the poses [x, y, angle] of a planar frame from a batch of states, in
        m and rad."""
        ...

    def velocities(self, states: StateBatchT, /) -> Float[Array, "T 3 M"]:
        """Extracts the velocities [x, y, angular] of a planar frame from a batch of
        states, in m/s and rad/s."""
        ...
