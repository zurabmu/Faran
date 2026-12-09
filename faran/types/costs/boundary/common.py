from typing import Protocol, TypedDict, Mapping

from faran.types.array import Array, DataType

from jaxtyping import Float


type BoundaryPoints = Float[Array, "L 2"]
type Breakpoint = float
type BoundaryWidthsDescription = Mapping[Breakpoint, "BoundaryWidths"]
"""Maps breakpoints, which are longitudinal positions along the path, to the widths of the
corridor. The widths at a breakpoint apply up to the next breakpoint.

Example:
    A corridor whose widths change at the longitudinal positions 0, 10 and 20:
    {
        0.0: {"left": 2.0, "right": 2.0},
        10.0: {"left": 1.5, "right": 2.5},
        20.0: {"left": 2.0, "right": 1.0},
    }
"""


class BoundaryWidths(TypedDict):
    left: float
    """Distance from the path to the left boundary."""

    right: float
    """Distance from the path to the right boundary."""


class BoundaryDistance(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T M"]:
        """Returns the distances between the ego vehicle and the nearest boundary as a NumPy
        array."""
        ...

    @property
    def horizon(self) -> int:
        """The time horizon over which the distances are defined."""
        ...

    @property
    def rollout_count(self) -> int:
        """The number of rollouts for which the distances are defined."""
        ...


class BoundaryDistanceExtractor[StateBatchT, DistanceT](Protocol):
    def __call__(self, *, states: StateBatchT) -> DistanceT:
        """Computes the distances between the ego vehicle and the nearest boundary."""
        ...


class ExplicitBoundary(Protocol):
    def left(self, *, sample_count: int = 100) -> BoundaryPoints:
        """Returns `sample_count` points of the left boundary, evenly spaced in the path
        parameter."""
        ...

    def right(self, *, sample_count: int = 100) -> BoundaryPoints:
        """Returns `sample_count` points of the right boundary, evenly spaced in the path
        parameter."""
        ...
