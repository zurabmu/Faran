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


class NumPyPlanarFramePoses(Protocol):
    def x(self) -> Float[Array, "T M"]:
        """Returns the x positions, in m."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y positions, in m."""
        ...

    def angle(self) -> Float[Array, "T M"]:
        """Returns the angles, counterclockwise from the x axis, in rad."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the poses."""
        ...


class NumPyPlanarFrameVelocities(Protocol):
    def x(self) -> Float[Array, "T M"]:
        """Returns the x velocities, in m/s."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y velocities, in m/s."""
        ...

    def angular(self) -> Float[Array, "T M"]:
        """Returns the angular velocities, counterclockwise, in rad/s."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the velocities."""
        ...


class NumPyPlanarFrameExtractor[StateBatchT](Protocol):
    def poses(self, states: StateBatchT, /) -> NumPyPlanarFramePoses:
        """Extracts the poses of a planar frame from a batch of states."""
        ...

    def velocities(self, states: StateBatchT, /) -> NumPyPlanarFrameVelocities:
        """Extracts the velocities of a planar frame from a batch of states."""
        ...
