from typing import NamedTuple, Protocol, runtime_checkable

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
        """Provides a preference score for each state sequence in the batch, where higher
        scores indicate more preferred trajectories."""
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
        """Returns the poses, velocities and accelerations that the tracked frame should
        have after each time step of the planning horizon."""
        ...


class ExternalPoseReference[PoseReferenceT](
    PoseReferenceProvider[PoseReferenceT], Protocol
):
    def replace(self, reference: PoseReferenceT) -> None:
        """Replaces the reference that later calls return."""
        ...


class PositionErrorWeights(NamedTuple):
    """The weights of the position error along and across the x axis of the reference
    pose."""

    along: float
    across: float

    @staticmethod
    def of(*, along: float = 0.0, across: float = 0.0) -> "PositionErrorWeights":
        """Creates the weights of the position error."""
        return PositionErrorWeights(along=along, across=across)


class PoseComponentWeights(NamedTuple):
    """The weights of the x, y and angle components of a velocity or acceleration
    error."""

    x: float
    y: float
    angle: float

    @staticmethod
    def of(
        *, x: float = 0.0, y: float = 0.0, angle: float = 0.0
    ) -> "PoseComponentWeights":
        """Creates the weights of the x, y and angle components."""
        return PoseComponentWeights(x=x, y=y, angle=angle)
