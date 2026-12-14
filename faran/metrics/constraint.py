from typing import Any
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    Array,
    StateSequence,
    SimulationData,
    Metric,
    Measurements,
    Positions,
    LateralPositions,
    PositionExtractor,
    Path,
    BoundaryDistance,
    BoundaryDistanceExtractor,
)
from faran.collectors import access
from faran.metrics.measurements import GrowingArray

from jaxtyping import Float, Bool

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class ConstraintViolationMetricResult:
    """Results of the constraint violation metric.

    Attributes:
        lateral_deviations: Lateral deviation from the reference path at each time step.
        boundary_distances: Signed distance to the nearest boundary of the corridor at
            each time step. The distance is positive while the vehicle is inside the
            corridor, and zero or negative at a violation.
    """

    lateral_deviations: Float[Array, " T"]
    boundary_distances: Float[Array, " T"]

    @cached_property
    def violations(self) -> Bool[Array, " T"]:
        """Whether the vehicle was outside the corridor at each time step."""
        return self.boundary_distances <= 0

    @cached_property
    def violation_detected(self) -> bool:
        """Whether the vehicle was outside the corridor at any time step."""
        return bool(self.violations.any())


@dataclass(kw_only=True, frozen=True)
class ConstraintViolationMeasurements(Measurements):
    lateral_deviations: GrowingArray
    boundary_distances: GrowingArray

    def append(
        self, later: "ConstraintViolationMeasurements"
    ) -> "ConstraintViolationMeasurements":
        return ConstraintViolationMeasurements(
            lateral_deviations=self.lateral_deviations.append(later.lateral_deviations),
            boundary_distances=self.boundary_distances.append(later.boundary_distances),
        )


@dataclass(kw_only=True, frozen=True)
class ConstraintViolationMetric[StateBatchT, PositionsT, LateralT, BoundaryDistanceT](
    Metric[ConstraintViolationMeasurements, ConstraintViolationMetricResult]
):
    """The constraint violation metric detects the time steps at which the vehicle is
    outside the corridor."""

    reference: Path[Any, Any, PositionsT, LateralT]
    boundary: BoundaryDistanceExtractor[StateBatchT, BoundaryDistanceT]
    position_extractor: PositionExtractor[StateBatchT, PositionsT]

    @staticmethod
    def create[S, P: Positions, L: LateralPositions, BD: BoundaryDistance](
        *,
        reference: Path[Any, Any, P, L],
        boundary: BoundaryDistanceExtractor[S, BD],
        position_extractor: PositionExtractor[S, P],
    ) -> "ConstraintViolationMetric[S, P, L, BD]":
        """Creates a metric that measures the distances to the corridor boundary and
        detects the time steps at which the vehicle is outside the corridor.

        Args:
            reference: Reference path that the lateral deviations are measured
                from.
            boundary: Computes the signed distances to the corridor boundary.
            position_extractor: Extracts the positions from the collected states.
        """
        return ConstraintViolationMetric(
            reference=reference,
            boundary=boundary,
            position_extractor=position_extractor,
        )

    def measure(self, data: SimulationData) -> ConstraintViolationMeasurements:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        state_batch = states.batched()

        positions = self.position_extractor(state_batch)
        lateral = self.reference.lateral(positions)
        boundary_distance = self.boundary(states=state_batch)

        return ConstraintViolationMeasurements(
            lateral_deviations=GrowingArray.of(np.asarray(lateral)[:, 0]),
            boundary_distances=GrowingArray.of(np.asarray(boundary_distance)[:, 0]),
        )

    def result(
        self, measurements: ConstraintViolationMeasurements
    ) -> ConstraintViolationMetricResult:
        return ConstraintViolationMetricResult(
            lateral_deviations=measurements.lateral_deviations.array,
            boundary_distances=measurements.boundary_distances.array,
        )

    @property
    def name(self) -> str:
        return "constraint-violation"
