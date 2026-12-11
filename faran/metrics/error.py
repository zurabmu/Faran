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
    PlanarFramePoseExtractor,
    PlanarPoseCoordinates,
    PlanarPoseReference,
    PlanarPoseTrajectory,
)
from faran.collectors import access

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
class MpccErrorMetric[StateBatchT](Metric[MpccErrorMetricResult]):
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

    def compute(self, data: SimulationData) -> MpccErrorMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        state_batch = states.batched()

        contouring_error = self.contouring.error(states=state_batch)
        lag_error = self.lag.error(states=state_batch)

        return MpccErrorMetricResult(
            contouring=np.asarray(contouring_error)[..., 0],
            lag=np.asarray(lag_error)[..., 0],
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
class PlanarPoseTrackingErrorMetric[StateBatchT](
    Metric[PlanarPoseTrackingErrorMetricResult]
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

    def compute(self, data: SimulationData) -> PlanarPoseTrackingErrorMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        poses = self.frame.poses(states.batched())
        target = self.reference.query(self.time.at(np.arange(poses.horizon))).poses()

        return PlanarPoseTrackingErrorMetricResult(
            position=np.linalg.norm(
                poses.positions()[..., 0] - target.positions(), axis=1
            ),
            target=target,
        )

    @property
    def name(self) -> str:
        return "planar-pose-tracking-error"
