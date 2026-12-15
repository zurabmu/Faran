from typing import Protocol, TypedDict, runtime_checkable

from faran.types.array import Array, DataType

from jaxtyping import Float


class Error(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T M"]:
        """Returns the error as a NumPy array."""
        ...


class Preference(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, " M"]:
        """Returns the preference as a NumPy array."""
        ...


class PositionExtractor[StateBatchT, PositionsT](Protocol):
    def __call__(self, states: StateBatchT, /) -> PositionsT:
        """Extracts (x, y) positions from a batch of states."""
        ...


@runtime_checkable
class TrajectoryPreferenceProvider[StateBatchT, PreferenceT](Protocol):
    def __call__(self, states: StateBatchT, /) -> PreferenceT:
        """Returns a preference for each rollout in the batch. A rollout with a higher
        preference is preferred."""
        ...


class ContouringCost[InputBatchT, StateBatchT, ErrorT = Error](Protocol):
    def error(self, *, states: StateBatchT) -> ErrorT:
        """Computes the contouring error for the given states."""
        ...


class LagCost[InputBatchT, StateBatchT, ErrorT = Error](Protocol):
    def error(self, *, states: StateBatchT) -> ErrorT:
        """Computes the lag error for the given states."""
        ...


class PoseReferenceProvider[PoseReferenceT](Protocol):
    def __call__(self) -> PoseReferenceT:
        """Returns the reference pose, velocity and acceleration of the tracked frame after
        each time step of the planning horizon."""
        ...


class ExternalPoseReference[PoseReferenceT](
    PoseReferenceProvider[PoseReferenceT], Protocol
):
    def replace(self, reference: PoseReferenceT) -> None:
        """Replaces the reference that later calls of the provider return."""
        ...


class FollowingPoseReference[PoseReferenceT](
    PoseReferenceProvider[PoseReferenceT], Protocol
):
    """Provides the pose reference of a trajectory over a horizon."""

    def start_at(self, *, step: int) -> None:
        """Starts the horizon of the provided reference at step `step`."""
        ...


class PlanarFramePoses(Protocol):
    def x(self) -> Float[Array, "T M"]:
        """Returns the x positions, in m."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y positions, in m."""
        ...

    def angle(self) -> Float[Array, "T M"]:
        """Returns the angles, counterclockwise from the x axis, in rad."""
        ...

    def positions(self) -> Float[Array, "T 2 M"]:
        """Returns the positions [x, y], in m."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the poses."""
        ...


class PlanarFramePoseExtractor[StateBatchT](Protocol):
    def poses(self, states: StateBatchT, /) -> PlanarFramePoses:
        """Extracts the poses of a planar frame from a batch of states."""
        ...


class PlanarPositionErrorWeights(TypedDict, total=False):
    """Weights of the squared position error along and across the x axis of a planar
    reference pose. A weight that is left out is zero."""

    along: float
    across: float


class PlanarPoseCoordinateWeights(TypedDict, total=False):
    """Weights of the squared x, y and angle coordinates of a planar velocity or
    acceleration error. A weight that is left out is zero."""

    x: float
    y: float
    angle: float
