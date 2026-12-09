from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyPlanarPoseCoordinates,
    NumPyPlanarPoseReference,
    PlanarPoseTrajectory,
    PlanarPose,
    PlanarPoint,
    PlanarAmplitude,
)

from jaxtyping import Float

import numpy as np

type NumPyPlanarPoseTrajectory = PlanarPoseTrajectory[NumPyPlanarPoseReference]


@dataclass(frozen=True)
class NumPyConstantPlanarPoseTrajectory(PlanarPoseTrajectory[NumPyPlanarPoseReference]):
    """A trajectory with the same pose at all times."""

    pose: PlanarPose

    @staticmethod
    def create(pose: PlanarPose) -> "NumPyConstantPlanarPoseTrajectory":
        """Creates a trajectory that stays at `pose`."""
        return NumPyConstantPlanarPoseTrajectory(pose)

    def query(self, times: Float[Array, " T"]) -> NumPyPlanarPoseReference:
        rest = NumPyPlanarPoseCoordinates.wrap(np.zeros((len(times), 3)))

        return NumPyPlanarPoseReference.create(
            poses=NumPyPlanarPoseCoordinates.wrap(
                np.tile(np.array(self.pose), (len(times), 1))
            ),
            velocities=rest,
            accelerations=rest,
        )


@dataclass(kw_only=True, frozen=True)
class NumPyCircularPlanarPoseTrajectory(PlanarPoseTrajectory[NumPyPlanarPoseReference]):
    """A trajectory whose position travels counterclockwise around a circle at a constant
    speed. The angle of the pose is the same at all times."""

    center: PlanarPoint
    radius: float
    angular_frequency: float
    phase: float
    angle: float

    @staticmethod
    def create(
        *,
        center: PlanarPoint,
        radius: float,
        period: float,
        phase: float = 0.0,
        angle: float = 0.0,
    ) -> "NumPyCircularPlanarPoseTrajectory":
        """Creates a circular trajectory.

        Args:
            center: The center of the circle.
            radius: The radius of the circle, in m.
            period: The duration of one revolution, in s.
            phase: The position on the circle at time zero, as an angle counterclockwise
                from the x axis, in rad.
            angle: The absolute angle of the pose, counterclockwise from the x axis, in
                rad.
        """
        assert period > 0.0, f"The period must be positive, found {period}."

        return NumPyCircularPlanarPoseTrajectory(
            center=center,
            radius=radius,
            angular_frequency=2.0 * np.pi / period,
            phase=phase,
            angle=angle,
        )

    def query(self, times: Float[Array, " T"]) -> NumPyPlanarPoseReference:
        position_angle = self.angular_frequency * times + self.phase

        return NumPyPlanarPoseReference.create(
            poses=self._poses_at(position_angle),
            velocities=self._velocities_at(position_angle),
            accelerations=self._accelerations_at(position_angle),
        )

    def _poses_at(
        self, position_angle: Float[Array, " T"]
    ) -> NumPyPlanarPoseCoordinates:
        center_x, center_y = self.center

        return NumPyPlanarPoseCoordinates.create(
            x=center_x + self.radius * np.cos(position_angle),
            y=center_y + self.radius * np.sin(position_angle),
            angle=np.full_like(position_angle, self.angle),
        )

    def _velocities_at(
        self, position_angle: Float[Array, " T"]
    ) -> NumPyPlanarPoseCoordinates:
        speed = self.radius * self.angular_frequency

        return NumPyPlanarPoseCoordinates.create(
            x=-speed * np.sin(position_angle),
            y=speed * np.cos(position_angle),
            angle=np.zeros_like(position_angle),
        )

    def _accelerations_at(
        self, position_angle: Float[Array, " T"]
    ) -> NumPyPlanarPoseCoordinates:
        centripetal = self.radius * self.angular_frequency**2

        return NumPyPlanarPoseCoordinates.create(
            x=-centripetal * np.cos(position_angle),
            y=-centripetal * np.sin(position_angle),
            angle=np.zeros_like(position_angle),
        )


@dataclass(kw_only=True, frozen=True)
class NumPyMinimumJerkPlanarPoseTrajectory(
    PlanarPoseTrajectory[NumPyPlanarPoseReference]
):
    """A trajectory in which each coordinate of the pose changes from a start value to
    an end value with a minimum-jerk profile. The motion starts and ends at rest."""

    start: Float[Array, " 3"]
    change: Float[Array, " 3"]
    start_time: float
    duration: float

    @staticmethod
    def create(
        *,
        start: PlanarPose,
        end: PlanarPose,
        start_time: float = 0.0,
        duration: float,
    ) -> "NumPyMinimumJerkPlanarPoseTrajectory":
        """Creates a minimum-jerk trajectory. The trajectory stays at `start` before
        `start_time`, and at `end` after the motion.

        Args:
            start: The pose before the motion.
            end: The pose after the motion.
            start_time: The time at which the motion starts, in s.
            duration: The duration of the motion, in s.
        """
        assert duration > 0.0, f"The duration must be positive, found {duration}."

        return NumPyMinimumJerkPlanarPoseTrajectory(
            start=np.array(start),
            change=np.array(end) - np.array(start),
            start_time=start_time,
            duration=duration,
        )

    def query(self, times: Float[Array, " T"]) -> NumPyPlanarPoseReference:
        progress = self._progress_at(times)

        return NumPyPlanarPoseReference.create(
            poses=NumPyPlanarPoseCoordinates.wrap(
                self.start + self.change * minimum_jerk.profile(progress)
            ),
            velocities=NumPyPlanarPoseCoordinates.wrap(
                self.change * minimum_jerk.rate(progress) / self.duration
            ),
            accelerations=NumPyPlanarPoseCoordinates.wrap(
                self.change * minimum_jerk.rate_change(progress) / self.duration**2
            ),
        )

    def _progress_at(self, times: Float[Array, " T"]) -> Float[Array, "T 1"]:
        return np.clip((times[:, None] - self.start_time) / self.duration, 0.0, 1.0)


@dataclass(kw_only=True, frozen=True)
class NumPySinusoidalPlanarPoseTrajectory(
    PlanarPoseTrajectory[NumPyPlanarPoseReference]
):
    """A trajectory in which each coordinate of the pose oscillates about a center
    pose, as `center + amplitude * sin(2π t / period + phase)`."""

    center: Float[Array, " 3"]
    amplitude: Float[Array, " 3"]
    angular_frequency: float
    phase: float

    @staticmethod
    def create(
        *,
        center: PlanarPose,
        amplitude: PlanarAmplitude,
        period: float,
        phase: float = 0.0,
    ) -> "NumPySinusoidalPlanarPoseTrajectory":
        """Creates a sinusoidal trajectory.

        Args:
            center: The pose that the trajectory oscillates about.
            amplitude: The amplitude of each coordinate of the pose.
            period: The duration of one oscillation, in s.
            phase: The phase at time zero, in rad.
        """
        assert period > 0.0, f"The period must be positive, found {period}."

        return NumPySinusoidalPlanarPoseTrajectory(
            center=np.array(center),
            amplitude=np.array(amplitude),
            angular_frequency=2.0 * np.pi / period,
            phase=phase,
        )

    def query(self, times: Float[Array, " T"]) -> NumPyPlanarPoseReference:
        oscillation_angle = self.angular_frequency * times[:, None] + self.phase
        sine, cosine = np.sin(oscillation_angle), np.cos(oscillation_angle)

        return NumPyPlanarPoseReference.create(
            poses=NumPyPlanarPoseCoordinates.wrap(self.center + self.amplitude * sine),
            velocities=NumPyPlanarPoseCoordinates.wrap(
                self.amplitude * self.angular_frequency * cosine
            ),
            accelerations=NumPyPlanarPoseCoordinates.wrap(
                -self.amplitude * self.angular_frequency**2 * sine
            ),
        )


@dataclass(frozen=True)
class NumPySummedPlanarPoseTrajectory(PlanarPoseTrajectory[NumPyPlanarPoseReference]):
    """The sum of several trajectories. The poses, velocities and accelerations are
    added coordinate by coordinate."""

    trajectories: tuple[NumPyPlanarPoseTrajectory, ...]

    @staticmethod
    def create(
        trajectories: Sequence[NumPyPlanarPoseTrajectory],
    ) -> "NumPySummedPlanarPoseTrajectory":
        """Creates a trajectory that adds `trajectories`, which must not be empty."""
        assert len(trajectories) > 0, "A sum needs at least one trajectory."

        return NumPySummedPlanarPoseTrajectory(tuple(trajectories))

    def query(self, times: Float[Array, " T"]) -> NumPyPlanarPoseReference:
        references = [trajectory.query(times) for trajectory in self.trajectories]

        return NumPyPlanarPoseReference.create(
            poses=sum_of([reference.poses() for reference in references]),
            velocities=sum_of([reference.velocities() for reference in references]),
            accelerations=sum_of(
                [reference.accelerations() for reference in references]
            ),
        )


class minimum_jerk:
    @staticmethod
    def profile(progress: Float[Array, "T 1"]) -> Float[Array, "T 1"]:
        return 10 * progress**3 - 15 * progress**4 + 6 * progress**5

    @staticmethod
    def rate(progress: Float[Array, "T 1"]) -> Float[Array, "T 1"]:
        return 30 * progress**2 - 60 * progress**3 + 30 * progress**4

    @staticmethod
    def rate_change(progress: Float[Array, "T 1"]) -> Float[Array, "T 1"]:
        return 60 * progress - 180 * progress**2 + 120 * progress**3


def sum_of(
    coordinates: Sequence[NumPyPlanarPoseCoordinates],
) -> NumPyPlanarPoseCoordinates:
    return NumPyPlanarPoseCoordinates.wrap(
        np.sum([part.array for part in coordinates], axis=0)
    )
