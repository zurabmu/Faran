from typing import Any
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    Array,
    StateSequence,
    ContouringCost,
    LagCost,
    SimulationData,
    Metric,
    PlanarFramePoseExtractor,
    PlanarPoseComponents,
    PlanarPoseReference,
    PlanarPoseTrajectory,
)
from faran.collectors import access

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class MpccErrorMetricResult:
    """Results of the MPCC error metric, including contouring and lag errors.

    Attributes:
        contouring: Contouring error at each time step.
        lag: Lag error at each time step.
    """

    contouring: Float[Array, " T"]
    lag: Float[Array, " T"]

    @cached_property
    def max_contouring(self) -> float:
        """Returns the maximum absolute contouring error detected."""
        return float(np.abs(self.contouring).max())

    @cached_property
    def max_lag(self) -> float:
        """Returns the maximum absolute lag error detected."""
        return float(np.abs(self.lag).max())


@dataclass(kw_only=True, frozen=True)
class MpccErrorMetric[StateBatchT](Metric[MpccErrorMetricResult]):
    """Metric evaluating contouring and lag errors in MPCC tracking."""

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
        position: Distance between the tracked frame and the target at each time
            step, in m.
        target: The pose of the trajectory at the time of each state.
    """

    position: Float[Array, " T"]
    target: PlanarPoseComponents


@dataclass(kw_only=True, frozen=True)
class PlanarPoseTrackingErrorMetric[StateBatchT](
    Metric[PlanarPoseTrackingErrorMetricResult]
):
    """Metric evaluating how far a tracked frame is from a pose trajectory."""

    reference: PlanarPoseTrajectory[PlanarPoseReference]
    frame: PlanarFramePoseExtractor[StateBatchT]
    time_step_size: float

    @staticmethod
    def create[S](
        *,
        reference: PlanarPoseTrajectory[PlanarPoseReference],
        frame: PlanarFramePoseExtractor[S],
        time_step_size: float,
    ) -> "PlanarPoseTrackingErrorMetric[S]":
        """Creates a metric that reports the distance between a frame and the
        trajectory that the frame tracks.

        The state collected at step k is compared with the trajectory at time
        k * `time_step_size`.

        Args:
            reference: The trajectory that the frame tracks.
            frame: Extracts the tracked frame from the collected states, such as
                `extract.serial.frame`.
            time_step_size: Time between consecutive states, in seconds.
        """
        return PlanarPoseTrackingErrorMetric(
            reference=reference, frame=frame, time_step_size=time_step_size
        )

    def compute(self, data: SimulationData) -> PlanarPoseTrackingErrorMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        poses = self.frame.poses(states.batched())
        target = self.reference.query(
            self.time_step_size * np.arange(poses.horizon)
        ).poses()

        return PlanarPoseTrackingErrorMetricResult(
            position=np.hypot(
                poses.x()[:, 0] - target.x(), poses.y()[:, 0] - target.y()
            ),
            target=target,
        )

    @property
    def name(self) -> str:
        return "planar-pose-tracking-error"
