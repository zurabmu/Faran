from typing import Any
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    Time,
    jaxtyped,
    Array,
    StateSequence,
    ContouringCost,
    LagCost,
    SimulationData,
    Metric,
    Measurements,
    PlanarFramePoseExtractor,
    PlanarPoseCoordinates,
    NumPyPlanarPoseCoordinates,
    PlanarPoseReference,
    PlanarPoseTrajectory,
)
from faran.collectors import access
from faran.metrics.measurements import GrowingArray

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class MpccErrorMetricResult:
    """Results of the MPCC error metric.

    Attributes:
        contouring: Contouring error at each time step.
        lag: Lag error at each time step.
    """

    contouring: Float[Array, " T"]
    lag: Float[Array, " T"]

    @cached_property
    def max_contouring(self) -> float:
        """Largest absolute contouring error over all time steps."""
        return float(np.abs(self.contouring).max())

    @cached_property
    def max_lag(self) -> float:
        """Largest absolute lag error over all time steps."""
        return float(np.abs(self.lag).max())


@dataclass(kw_only=True, frozen=True)
class MpccErrorMeasurements(Measurements):
    contouring: GrowingArray
    lag: GrowingArray

    def append(self, later: "MpccErrorMeasurements") -> "MpccErrorMeasurements":
        return MpccErrorMeasurements(
            contouring=self.contouring.append(later.contouring),
            lag=self.lag.append(later.lag),
        )


@dataclass(kw_only=True, frozen=True)
class MpccErrorMetric[StateBatchT](
    Metric[MpccErrorMeasurements, MpccErrorMetricResult]
):
    """The MPCC error metric computes the contouring and lag errors of the collected
    states."""

    contouring: ContouringCost[Any, StateBatchT]
    lag: LagCost[Any, StateBatchT]

    @staticmethod
    def create(
        *,
        contouring: ContouringCost[Any, StateBatchT],
        lag: LagCost[Any, StateBatchT],
    ) -> "MpccErrorMetric[StateBatchT]":
        """Creates a metric that reports the contouring and lag errors of an MPCC planner.

        Args:
            contouring: The contouring cost returned by `mppi.mpcc`.
            lag: The lag cost returned by `mppi.mpcc`.
        """
        return MpccErrorMetric(contouring=contouring, lag=lag)

    def measure(self, data: SimulationData) -> MpccErrorMeasurements:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        state_batch = states.batched()

        contouring_error = self.contouring.error(states=state_batch)
        lag_error = self.lag.error(states=state_batch)

        return MpccErrorMeasurements(
            contouring=GrowingArray.of(np.asarray(contouring_error)[..., 0]),
            lag=GrowingArray.of(np.asarray(lag_error)[..., 0]),
        )

    def result(self, measurements: MpccErrorMeasurements) -> MpccErrorMetricResult:
        return MpccErrorMetricResult(
            contouring=measurements.contouring.array, lag=measurements.lag.array
        )

    @property
    def name(self) -> str:
        return "mpcc-error"


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class PlanarPoseTrackingErrorMetricResult:
    """Results of the planar pose tracking error metric.

    Attributes:
        position: Distance between the tracked frame and the reference trajectory at
            each time step, in meters.
        target: Pose of the reference trajectory at each time step.
    """

    position: Float[Array, " T"]
    target: PlanarPoseCoordinates


@dataclass(kw_only=True, frozen=True)
class PlanarPoseTrackingErrorMeasurements(Measurements):
    position: GrowingArray
    target: GrowingArray

    def append(
        self, later: "PlanarPoseTrackingErrorMeasurements"
    ) -> "PlanarPoseTrackingErrorMeasurements":
        return PlanarPoseTrackingErrorMeasurements(
            position=self.position.append(later.position),
            target=self.target.append(later.target),
        )


@dataclass(kw_only=True, frozen=True)
class PlanarPoseTrackingErrorMetric[StateBatchT](
    Metric[PlanarPoseTrackingErrorMeasurements, PlanarPoseTrackingErrorMetricResult]
):
    """The planar pose tracking error metric measures the distance between a planar
    frame of the states and the reference trajectory that the frame tracks."""

    reference: PlanarPoseTrajectory[PlanarPoseReference]
    frame: PlanarFramePoseExtractor[StateBatchT]
    time: Time

    @staticmethod
    def create[S](
        *,
        reference: PlanarPoseTrajectory[PlanarPoseReference],
        frame: PlanarFramePoseExtractor[S],
        time: Time,
    ) -> "PlanarPoseTrackingErrorMetric[S]":
        """Creates a metric that reports the distance between a frame and the
        reference trajectory that the frame tracks.

        Args:
            reference: Reference trajectory that the frame tracks.
            frame: Extracts the tracked frame from the collected states, such as
                `extract.serial.frame`.
            time: The time configuration of the collected states.
        """
        return PlanarPoseTrackingErrorMetric(
            reference=reference, frame=frame, time=time
        )

    def measure(self, data: SimulationData) -> PlanarPoseTrackingErrorMeasurements:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        poses = self.frame.poses(states.batched())
        target = self.reference.query(
            self.time.at(data.first_step + np.arange(poses.horizon))
        ).poses()

        return PlanarPoseTrackingErrorMeasurements(
            position=GrowingArray.of(
                np.linalg.norm(poses.positions()[..., 0] - target.positions(), axis=1)
            ),
            target=GrowingArray.of(target),
        )

    def result(
        self, measurements: PlanarPoseTrackingErrorMeasurements
    ) -> PlanarPoseTrackingErrorMetricResult:
        return PlanarPoseTrackingErrorMetricResult(
            position=measurements.position.array,
            target=NumPyPlanarPoseCoordinates.wrap(measurements.target.array),
        )

    @property
    def name(self) -> str:
        return "planar-pose-tracking-error"
