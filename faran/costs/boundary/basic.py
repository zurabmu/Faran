from dataclasses import dataclass

from faran.types import (
    Array,
    CostFunction,
    ControlInputBatch,
    Path,
    BoundaryPoints,
    BoundaryWidthsDescription,
    NumPyReferencePoints,
    NumPyBoundaryDistance,
    NumPyBoundaryDistanceExtractor,
    NumPyCosts,
    NumPyPathParameters,
    NumPyPositions,
    NumPyLateralPositions,
    NumPyPositionExtractor,
)
from faran.states import NumPySimpleCosts

from jaxtyping import Float

import numpy as np


@dataclass(frozen=True)
class NumPyBoundaryCost[StateT](CostFunction[ControlInputBatch, StateT, NumPyCosts]):
    """Penalizes states whose distance to the boundary of the corridor is below a
    threshold."""

    distance: NumPyBoundaryDistanceExtractor[StateT, NumPyBoundaryDistance]
    distance_threshold: float
    weight: float

    @staticmethod
    def create[S](
        *,
        distance: NumPyBoundaryDistanceExtractor[S, NumPyBoundaryDistance],
        distance_threshold: float,
        weight: float,
    ) -> "NumPyBoundaryCost[S]":
        """Creates a boundary cost implemented with NumPy. The cost of a state is the
        amount by which the distance of the state to the boundary falls below the
        threshold.

        Args:
            distance: Computes the signed distance of each state to the boundary of
                the corridor. The distance is positive inside the corridor.
            distance_threshold: The distance to the boundary, in meters, below which
                a state has a cost.
            weight: The weight of the boundary cost.
        """
        return NumPyBoundaryCost(
            distance=distance, distance_threshold=distance_threshold, weight=weight
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateT) -> NumPyCosts:
        cost = self.distance_threshold - self.distance(states=states).array

        return NumPySimpleCosts(self.weight * np.clip(cost, 0, None))


@dataclass(kw_only=True, frozen=True)
class NumPyFixedWidthBoundary[StateT](
    NumPyBoundaryDistanceExtractor[StateT, NumPyBoundaryDistance]
):
    """The boundary of a corridor with a fixed width around a reference path."""

    reference: Path[
        NumPyPathParameters, NumPyReferencePoints, NumPyPositions, NumPyLateralPositions
    ]
    position_extractor: NumPyPositionExtractor[StateT]
    _left: float
    _right: float

    @staticmethod
    def create[S](
        *,
        reference: Path[
            NumPyPathParameters,
            NumPyReferencePoints,
            NumPyPositions,
            NumPyLateralPositions,
        ],
        position_extractor: NumPyPositionExtractor[S],
        left: float,
        right: float,
    ) -> "NumPyFixedWidthBoundary[S]":
        """Creates a boundary distance extractor implemented with NumPy, for a corridor
        with a fixed width. The left and right sides of the corridor can have different
        widths, and the sum of the two widths must not be negative.

        Args:
            reference: The reference path at the center of the corridor.
            position_extractor: Extracts the positions from a state batch.
            left: The width of the left side of the corridor.
            right: The width of the right side of the corridor.
        """
        assert left >= -right, (
            f"The boundaries appear to be inverted. Left: {left}, Right: {right}. "
            f"Make sure the total width (left + right) is non-negative, got {left + right}."
        )

        return NumPyFixedWidthBoundary(
            reference=reference,
            position_extractor=position_extractor,
            _left=left,
            _right=right,
        )

    def __call__(self, *, states: StateT) -> NumPyBoundaryDistance:
        positions = self.position_extractor(states)
        lateral = self.reference.lateral(positions)

        distance_to_left = self._left + lateral.array
        distance_to_right = self._right - lateral.array

        return NumPyBoundaryDistance(np.minimum(distance_to_left, distance_to_right))

    def left(self, *, sample_count: int = 100) -> BoundaryPoints:
        s = NumPyPathParameters(
            np.linspace(0, self.reference.path_length, sample_count).reshape(-1, 1)
        )

        return (
            self.reference.query(s).positions
            - self._left * self.reference.normal(s).array
        )[..., 0]

    def right(self, *, sample_count: int = 100) -> BoundaryPoints:
        s = NumPyPathParameters(
            np.linspace(0, self.reference.path_length, sample_count).reshape(-1, 1)
        )

        return (
            self.reference.query(s).positions
            + self._right * self.reference.normal(s).array
        )[..., 0]


@dataclass(kw_only=True, frozen=True)
class NumPyPiecewiseFixedWidthBoundary[StateT](
    NumPyBoundaryDistanceExtractor[StateT, NumPyBoundaryDistance]
):
    """The boundary of a corridor around a reference path, with a fixed width on each
    segment of the path."""

    reference: Path[
        NumPyPathParameters, NumPyReferencePoints, NumPyPositions, NumPyLateralPositions
    ]
    position_extractor: NumPyPositionExtractor[StateT]
    breakpoints: Float[Array, " B"]
    left_widths: Float[Array, " B"]
    right_widths: Float[Array, " B"]

    @staticmethod
    def create[S](
        *,
        reference: Path[
            NumPyPathParameters,
            NumPyReferencePoints,
            NumPyPositions,
            NumPyLateralPositions,
        ],
        position_extractor: NumPyPositionExtractor[S],
        widths: BoundaryWidthsDescription,
    ) -> "NumPyPiecewiseFixedWidthBoundary[S]":
        """Creates a boundary distance extractor implemented with NumPy, for a corridor
        whose width is constant on each segment of the path. The segments can have
        different left and right widths.

        Args:
            reference: The reference path at the center of the corridor.
            position_extractor: Extracts the positions from a state batch.
            widths: Maps the longitudinal position at which each segment starts to the
                left and right widths of the corridor on the segment.
        """
        sorted_breakpoints = sorted(widths.keys())

        return NumPyPiecewiseFixedWidthBoundary(
            reference=reference,
            position_extractor=position_extractor,
            breakpoints=np.array(sorted_breakpoints),
            left_widths=np.array([widths[s]["left"] for s in sorted_breakpoints]),
            right_widths=np.array([widths[s]["right"] for s in sorted_breakpoints]),
        )

    def __call__(self, *, states: StateT) -> NumPyBoundaryDistance:
        positions = self.position_extractor(states)
        lateral = self.reference.lateral(positions)
        longitudinal = self.reference.longitudinal(positions)

        segment_indices = (
            np.searchsorted(self.breakpoints, longitudinal.array, side="right") - 1
        )
        segment_indices = np.clip(segment_indices, 0, len(self.breakpoints) - 1)

        left = self.left_widths[segment_indices]
        right = self.right_widths[segment_indices]

        distance_to_left = left + lateral.array
        distance_to_right = right - lateral.array

        return NumPyBoundaryDistance(np.minimum(distance_to_left, distance_to_right))

    def left(self, *, sample_count: int = 100) -> BoundaryPoints:
        s_values = np.linspace(0, self.reference.path_length, sample_count)
        s = NumPyPathParameters(s_values.reshape(-1, 1))

        segment_indices = np.searchsorted(self.breakpoints, s_values, side="right") - 1
        segment_indices = np.clip(segment_indices, 0, len(self.breakpoints) - 1)
        left = self.left_widths[segment_indices]

        return (
            self.reference.query(s).positions
            - left[:, np.newaxis, np.newaxis] * self.reference.normal(s).array
        )[..., 0]

    def right(self, *, sample_count: int = 100) -> BoundaryPoints:
        s_values = np.linspace(0, self.reference.path_length, sample_count)
        s = NumPyPathParameters(s_values.reshape(-1, 1))

        segment_indices = np.searchsorted(self.breakpoints, s_values, side="right") - 1
        segment_indices = np.clip(segment_indices, 0, len(self.breakpoints) - 1)
        right = self.right_widths[segment_indices]

        return (
            self.reference.query(s).positions
            + right[:, np.newaxis, np.newaxis] * self.reference.normal(s).array
        )[..., 0]
