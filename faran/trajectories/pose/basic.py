from typing import Iterable, Sequence
from dataclasses import dataclass

from faran.types import Array, NumPyPoseReference, PoseTrajectory

from jaxtyping import Float

import numpy as np

type NumPyPoseTrajectory = PoseTrajectory[NumPyPoseReference]
type Pose = tuple[float, float, float]


@dataclass(frozen=True)
class NumPyConstantPoseTrajectory(PoseTrajectory[NumPyPoseReference]):
    """Stays at one pose (x, y, angle), in m and rad."""

    pose: Pose

    @staticmethod
    def create(pose: Pose) -> "NumPyConstantPoseTrajectory":
        return NumPyConstantPoseTrajectory(pose)

    def query(self, times: Float[Array, " T"]) -> NumPyPoseReference:
        zeros = np.zeros((len(times), 3))

        return NumPyPoseReference.create(
            poses=np.tile(np.array(self.pose), (len(times), 1)),
            velocities=zeros,
            accelerations=zeros,
        )


@dataclass(kw_only=True, frozen=True)
class NumPyCircularPoseTrajectory(PoseTrajectory[NumPyPoseReference]):
    """Moves counterclockwise around a circle at constant speed, with a constant
    angle."""

    center: tuple[float, float]
    radius: float
    period: float
    phase: float
    angle: float

    @staticmethod
    def create(
        *,
        center: tuple[float, float],
        radius: float,
        period: float,
        phase: float = 0.0,
        angle: float = 0.0,
    ) -> "NumPyCircularPoseTrajectory":
        """Creates a circular trajectory.

        Args:
            center: The (x, y) center of the circle, in m.
            radius: Radius of the circle, in m.
            period: Duration of one revolution, in s.
            phase: Position on the circle at time zero, as an angle counterclockwise
                from the x axis, in rad.
            angle: The angle of the pose, in rad.
        """
        assert period > 0.0, f"The period must be positive, found {period}."

        return NumPyCircularPoseTrajectory(
            center=center, radius=radius, period=period, phase=phase, angle=angle
        )

    def query(self, times: Float[Array, " T"]) -> NumPyPoseReference:
        angular_frequency = 2.0 * np.pi / self.period
        position_angle = angular_frequency * times + self.phase
        cos, sin = np.cos(position_angle), np.sin(position_angle)
        center_x, center_y = self.center
        speed = self.radius * angular_frequency
        centripetal = speed * angular_frequency
        zeros = np.zeros_like(times)

        return NumPyPoseReference.create(
            poses=np.stack(
                [
                    center_x + self.radius * cos,
                    center_y + self.radius * sin,
                    np.full_like(times, self.angle),
                ],
                axis=1,
            ),
            velocities=np.stack([-speed * sin, speed * cos, zeros], axis=1),
            accelerations=np.stack(
                [-centripetal * cos, -centripetal * sin, zeros], axis=1
            ),
        )


@dataclass(kw_only=True, frozen=True)
class NumPyMinimumJerkPoseTrajectory(PoseTrajectory[NumPyPoseReference]):
    """Moves from one pose to another with a minimum-jerk profile, which starts and
    ends at rest. Each component of the pose changes along a straight line."""

    start: Pose
    end: Pose
    start_time: float
    duration: float

    @staticmethod
    def create(
        *,
        start: Pose,
        end: Pose,
        start_time: float = 0.0,
        duration: float,
    ) -> "NumPyMinimumJerkPoseTrajectory":
        """Creates a minimum-jerk trajectory. The trajectory stays at `start` before
        `start_time`, and at `end` after the motion.

        Args:
            start: The pose (x, y, angle) before the motion, in m and rad.
            end: The pose (x, y, angle) after the motion, in m and rad.
            start_time: When the motion starts, in s.
            duration: Duration of the motion, in s.
        """
        assert duration > 0.0, f"The duration must be positive, found {duration}."

        return NumPyMinimumJerkPoseTrajectory(
            start=start, end=end, start_time=start_time, duration=duration
        )

    def query(self, times: Float[Array, " T"]) -> NumPyPoseReference:
        # The derivatives of the profile are zero at both ends, so clipping the progress
        # also holds the pose before and after the motion.
        progress = np.clip((times - self.start_time) / self.duration, 0.0, 1.0)
        start = np.array(self.start)
        change = np.array(self.end) - start
        profile = 10 * progress**3 - 15 * progress**4 + 6 * progress**5
        rate = (30 * progress**2 - 60 * progress**3 + 30 * progress**4) / self.duration
        rate_change = (60 * progress - 180 * progress**2 + 120 * progress**3) / (
            self.duration**2
        )

        return NumPyPoseReference.create(
            poses=start + profile[:, None] * change,
            velocities=rate[:, None] * change,
            accelerations=rate_change[:, None] * change,
        )


@dataclass(kw_only=True, frozen=True)
class NumPySinusoidalPoseTrajectory(PoseTrajectory[NumPyPoseReference]):
    """Oscillates each component of the pose about a center pose, as
    `center + amplitude * sin(2π t / period + phase)`."""

    center: Pose
    amplitude: Pose
    period: float
    phase: float

    @staticmethod
    def create(
        *,
        center: Pose,
        amplitude: Pose,
        period: float,
        phase: float = 0.0,
    ) -> "NumPySinusoidalPoseTrajectory":
        """Creates a sinusoidal trajectory.

        Args:
            center: The pose (x, y, angle) the trajectory oscillates about, in m and
                rad.
            amplitude: Amplitude of each component of the pose, in m and rad.
            period: Duration of one oscillation, in s.
            phase: Phase at time zero, in rad.
        """
        assert period > 0.0, f"The period must be positive, found {period}."

        return NumPySinusoidalPoseTrajectory(
            center=center, amplitude=amplitude, period=period, phase=phase
        )

    def query(self, times: Float[Array, " T"]) -> NumPyPoseReference:
        angular_frequency = 2.0 * np.pi / self.period
        oscillation_angle = (angular_frequency * times + self.phase)[:, None]
        amplitude = np.array(self.amplitude)

        return NumPyPoseReference.create(
            poses=np.array(self.center) + amplitude * np.sin(oscillation_angle),
            velocities=amplitude * angular_frequency * np.cos(oscillation_angle),
            accelerations=-amplitude * angular_frequency**2 * np.sin(oscillation_angle),
        )


@dataclass(frozen=True)
class NumPySummedPoseTrajectory(PoseTrajectory[NumPyPoseReference]):
    """Adds the poses, velocities and accelerations of several trajectories, component
    by component."""

    trajectories: tuple[NumPyPoseTrajectory, ...]

    @staticmethod
    def create(
        trajectories: Sequence[NumPyPoseTrajectory],
    ) -> "NumPySummedPoseTrajectory":
        assert len(trajectories) > 0, "A sum needs at least one trajectory."

        return NumPySummedPoseTrajectory(tuple(trajectories))

    def query(self, times: Float[Array, " T"]) -> NumPyPoseReference:
        references = [trajectory.query(times) for trajectory in self.trajectories]

        return NumPyPoseReference.create(
            poses=sum_of(reference.poses() for reference in references),
            velocities=sum_of(reference.velocities() for reference in references),
            accelerations=sum_of(reference.accelerations() for reference in references),
        )


def sum_of(arrays: Iterable[Float[Array, "T 3"]]) -> Float[Array, "T 3"]:
    return np.sum(np.stack(list(arrays)), axis=0)
