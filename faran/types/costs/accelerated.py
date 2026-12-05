from typing import Protocol

from faran.types.paths import JaxPathParameters, JaxPositions, JaxHeadings
from faran.types.costs.common import PositionExtractor

from jaxtyping import Array as JaxArray, Float


class JaxPathParameterExtractor[StateBatchT](Protocol):
    def __call__(self, states: StateBatchT, /) -> JaxPathParameters:
        """Extracts path parameters from a batch of states."""
        ...


class JaxPathVelocityExtractor[InputBatchT](Protocol):
    def __call__(self, inputs: InputBatchT, /) -> Float[JaxArray, "T M"]:
        """Extracts path velocities from a batch of control inputs."""
        ...


class JaxPositionExtractor[StateBatchT](
    PositionExtractor[StateBatchT, JaxPositions], Protocol
): ...


class JaxHeadingExtractor[StateBatchT](Protocol):
    def __call__(self, states: StateBatchT, /) -> JaxHeadings:
        """Extracts heading angles from a batch of states."""
        ...


class JaxPlanarFramePoses(Protocol):
    @property
    def x_array(self) -> Float[JaxArray, "T M"]:
        """The x positions, in m."""
        ...

    @property
    def y_array(self) -> Float[JaxArray, "T M"]:
        """The y positions, in m."""
        ...

    @property
    def angle_array(self) -> Float[JaxArray, "T M"]:
        """The angles, counterclockwise from the x axis, in rad."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the poses."""
        ...


class JaxPlanarFrameVelocities(Protocol):
    @property
    def x_array(self) -> Float[JaxArray, "T M"]:
        """The x velocities, in m/s."""
        ...

    @property
    def y_array(self) -> Float[JaxArray, "T M"]:
        """The y velocities, in m/s."""
        ...

    @property
    def angular_array(self) -> Float[JaxArray, "T M"]:
        """The angular velocities, counterclockwise, in rad/s."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the velocities."""
        ...


class JaxPlanarFrameExtractor[StateBatchT](Protocol):
    def poses(self, states: StateBatchT, /) -> JaxPlanarFramePoses:
        """Extracts the poses of a planar frame from a batch of states. The poses must
        be a pytree."""
        ...

    def velocities(self, states: StateBatchT, /) -> JaxPlanarFrameVelocities:
        """Extracts the velocities of a planar frame from a batch of states. The
        velocities must be a pytree."""
        ...
