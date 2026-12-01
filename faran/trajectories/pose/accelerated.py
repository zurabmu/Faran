from typing import Sequence
from dataclasses import dataclass

from faran.types import Array, JaxPoseReference, PoseTrajectory
from faran.trajectories.pose.basic import (
    NumPyPoseTrajectory,
    NumPyConstantPoseTrajectory,
    NumPyCircularPoseTrajectory,
    NumPyMinimumJerkPoseTrajectory,
    NumPySinusoidalPoseTrajectory,
    NumPySummedPoseTrajectory,
    Pose,
)

from jaxtyping import Array as JaxArray, Float

import numpy as np


@dataclass(frozen=True)
class JaxPoseTrajectory(PoseTrajectory[JaxPoseReference]):
    """A pose trajectory whose references hold JAX arrays. Query it outside compiled
    functions."""

    trajectory: NumPyPoseTrajectory

    @staticmethod
    def constant(pose: Pose) -> "JaxPoseTrajectory":
        """Creates a trajectory as `NumPyConstantPoseTrajectory.create` does."""
        return JaxPoseTrajectory(NumPyConstantPoseTrajectory.create(pose))

    @staticmethod
    def circle(
        *,
        center: tuple[float, float],
        radius: float,
        period: float,
        phase: float = 0.0,
        angle: float = 0.0,
    ) -> "JaxPoseTrajectory":
        """Creates a trajectory as `NumPyCircularPoseTrajectory.create` does."""
        return JaxPoseTrajectory(
            NumPyCircularPoseTrajectory.create(
                center=center, radius=radius, period=period, phase=phase, angle=angle
            )
        )

    @staticmethod
    def minimum_jerk(
        *,
        start: Pose,
        end: Pose,
        start_time: float = 0.0,
        duration: float,
    ) -> "JaxPoseTrajectory":
        """Creates a trajectory as `NumPyMinimumJerkPoseTrajectory.create` does."""
        return JaxPoseTrajectory(
            NumPyMinimumJerkPoseTrajectory.create(
                start=start, end=end, start_time=start_time, duration=duration
            )
        )

    @staticmethod
    def sinusoid(
        *,
        center: Pose,
        amplitude: Pose,
        period: float,
        phase: float = 0.0,
    ) -> "JaxPoseTrajectory":
        """Creates a trajectory as `NumPySinusoidalPoseTrajectory.create` does."""
        return JaxPoseTrajectory(
            NumPySinusoidalPoseTrajectory.create(
                center=center, amplitude=amplitude, period=period, phase=phase
            )
        )

    @staticmethod
    def sum(trajectories: Sequence["JaxPoseTrajectory"]) -> "JaxPoseTrajectory":
        """Creates a trajectory as `NumPySummedPoseTrajectory.create` does."""
        return JaxPoseTrajectory(
            NumPySummedPoseTrajectory.create(
                [trajectory.trajectory for trajectory in trajectories]
            )
        )

    def query(
        self, times: Float[Array, " T"] | Float[JaxArray, " T"]
    ) -> JaxPoseReference:
        reference = self.trajectory.query(np.asarray(times))

        return JaxPoseReference.create(
            poses=reference.poses(),
            velocities=reference.velocities(),
            accelerations=reference.accelerations(),
        )
