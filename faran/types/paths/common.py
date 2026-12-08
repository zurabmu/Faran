from typing import Protocol, Final, Any

from faran.types.array import Array

from jaxtyping import Float
from numtypes import D

D_R: Final = 3

type D_r = D[3]
"""Dimensionality of reference points (x, y, heading)."""


class Positions(Protocol):
    def __array__(self) -> Float[Array, "T 2 M"]:
        """Returns the positions as a NumPy array."""
        ...

    def x(self) -> Float[Array, "T M"]:
        """Returns the x coordinates of the positions."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y coordinates of the positions."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the time horizon of the positions."""
        ...

    @property
    def rollout_count(self) -> int:
        """Returns the rollout count of the positions."""
        ...


class LateralPositions(Protocol):
    def __array__(self) -> Float[Array, "T M"]:
        """Returns the lateral positions as a NumPy array."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the time horizon of the lateral positions."""
        ...

    @property
    def rollout_count(self) -> int:
        """Returns the rollout count of the lateral positions."""
        ...


class LongitudinalPositions(Protocol):
    def __array__(self) -> Float[Array, "T M"]:
        """Returns the longitudinal positions as a NumPy array."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the time horizon of the longitudinal positions."""
        ...

    @property
    def rollout_count(self) -> int:
        """Returns the rollout count of the longitudinal positions."""
        ...


class PathParameters(Protocol):
    def __array__(self) -> Float[Array, "T M"]:
        """Returns the path parameters as a NumPy array."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the time horizon of the path parameters."""
        ...

    @property
    def rollout_count(self) -> int:
        """Returns the rollout count of the path parameters."""
        ...


class PathParameterSequence(Protocol):
    def __array__(self) -> Float[Array, " T"]:
        """Returns the path parameters as a NumPy array."""
        ...

    def step(self, index: int) -> float:
        """Returns the path parameter at the given time step."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the number of time steps of the path parameter sequence."""
        ...


class ReferencePoints(Protocol):
    def __array__(self) -> Float[Array, f"T {D_R} M"]:
        """Returns the reference points as a NumPy array."""
        ...

    def x(self) -> Float[Array, "T M"]:
        """Returns the x coordinates of the reference points."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y coordinates of the reference points."""
        ...

    def heading(self) -> Float[Array, "T M"]:
        """Returns the heading angles of the reference points."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the time horizon of the reference points."""
        ...

    @property
    def rollout_count(self) -> int:
        """Returns the rollout count of the reference points."""
        ...


class Normals(Protocol):
    def __array__(self) -> Float[Array, "T 2 M"]:
        """Returns the normal vectors as a NumPy array."""
        ...

    def x(self) -> Float[Array, "T M"]:
        """Returns the x elements of the normal vectors."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y elements of the normal vectors."""
        ...

    @property
    def horizon(self) -> int:
        """Returns the time horizon of the normal vectors."""
        ...

    @property
    def rollout_count(self) -> int:
        """Returns the rollout count of the normal vectors."""
        ...


class Path[
    PathParametersT,
    ReferencePointsT,
    PositionsT = Any,
    LateralT = Any,
    LongitudinalT = Any,
    NormalT = Any,
](Protocol):
    def query(self, parameters: PathParametersT) -> ReferencePointsT:
        """Queries the path at the given path parameters, returning the reference points."""
        ...

    def lateral(self, positions: PositionsT) -> LateralT:
        """Computes the lateral deviation from the path for each position."""
        ...

    def longitudinal(self, positions: PositionsT) -> LongitudinalT:
        """Computes the longitudinal coordinate along the path for each position."""
        ...

    def normal(self, parameters: PathParametersT) -> NormalT:
        """Computes the normal vectors of the path at the given path parameters."""
        ...

    @property
    def end(self) -> tuple[float, float]:
        """Returns the (x, y) position of the final point of the reference path."""
        ...

    @property
    def path_length(self) -> float:
        """Returns the parameterization length of the reference path.

        Note:
            This is not necessarily the same as the length of the path itself, i.e.
            the integral of the arc length. For example, for a straight line from (0, 0) to (1, 1),
            the path length can be any number (e.g., 2.0, 5.0, 1e6, etc.), even though the actual
            length of the path is sqrt(2).
        """
        ...

    @property
    def natural_length(self) -> float:
        """Returns the natural length of the path (i.e., the integral of the arc length)."""
        ...
