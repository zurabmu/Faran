from typing import Any
from dataclasses import dataclass

from faran.types import (
    Time,
    jaxtyped,
    Array,
    StateSequence,
    SimulationData,
    Metric,
    Measurements,
    Positions,
    PositionExtractor,
    Path,
    LateralPositions,
)
from faran.collectors import access

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class ComfortMetricResult:
    """Results of the comfort metric.

    Attributes:
        lateral_acceleration: Lateral acceleration at each time step.
        lateral_jerk: Lateral jerk at each time step.
    """

    lateral_acceleration: Float[Array, " T"]
    lateral_jerk: Float[Array, " T"]


@jaxtyped
@dataclass(frozen=True)
class ComfortMeasurements(Measurements):
    lateral_deviations: Float[Array, " T"]

    def append(self, later: "ComfortMeasurements") -> "ComfortMeasurements":
        return ComfortMeasurements(
            np.concatenate([self.lateral_deviations, later.lateral_deviations])
        )


@dataclass(kw_only=True, frozen=True)
class ComfortMetric[StateBatchT, PositionsT, LateralT](
    Metric[ComfortMeasurements, ComfortMetricResult]
):
    """The comfort metric computes the lateral acceleration and jerk of the vehicle
    relative to a reference path."""

    reference: Path[Any, Any, PositionsT, LateralT]
    time: Time
    position_extractor: PositionExtractor[StateBatchT, PositionsT]

    @staticmethod
    def create[S, P: Positions, L: LateralPositions](
        *,
        reference: Path[Any, Any, P, L],
        time: Time,
        position_extractor: PositionExtractor[S, P],
    ) -> "ComfortMetric[S, P, L]":
        """Creates a metric that computes the lateral acceleration and jerk from the
        lateral deviations by finite differences.

        Args:
            reference: Reference path that the lateral deviations are measured
                from.
            time: The time configuration of the collected states.
            position_extractor: Extracts the positions from the collected states.
        """
        return ComfortMetric(
            reference=reference,
            time=time,
            position_extractor=position_extractor,
        )

    def measure(self, data: SimulationData) -> ComfortMeasurements:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        lateral_deviations = self.reference.lateral(
            self.position_extractor(states.batched())
        )

        return ComfortMeasurements(np.asarray(lateral_deviations)[:, 0])

    def result(self, measurements: ComfortMeasurements) -> ComfortMetricResult:
        lateral_velocity = checked_gradient(
            measurements.lateral_deviations, self.time.step_size
        )
        lateral_acceleration = checked_gradient(lateral_velocity, self.time.step_size)
        lateral_jerk = checked_gradient(lateral_acceleration, self.time.step_size)

        return ComfortMetricResult(
            lateral_acceleration=lateral_acceleration, lateral_jerk=lateral_jerk
        )

    @property
    def name(self) -> str:
        return "comfort"


def checked_gradient(y: Float[Array, " L"], dx: float) -> Float[Array, " L"]:
    if y.shape[0] < 2:
        return np.zeros_like(y)

    return np.gradient(y, dx)
