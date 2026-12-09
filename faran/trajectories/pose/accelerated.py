from typing import Protocol, Sequence
from dataclasses import dataclass

from faran.types import (
    Array,
    JaxPlanarPoseCoordinates,
    JaxPlanarPoseReference,
    PlanarPoseTrajectory,
    PlanarPose,
    PlanarPoint,
    PlanarAmplitude,
)

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp

type Times = Float[Array, " T"] | Float[JaxArray, " T"]


class JaxPlanarPoseTrajectory(PlanarPoseTrajectory[JaxPlanarPoseReference], Protocol):
    def query(self, times: Times) -> JaxPlanarPoseReference:
        """Returns the poses, velocities and accelerations of the trajectory at `times`,
        which are in s and can be NumPy or JAX arrays."""
        ...


@dataclass(frozen=True)
class JaxConstantPlanarPoseTrajectory(JaxPlanarPoseTrajectory):
    """A trajectory with the same pose at all times."""

    pose: Float[JaxArray, " 3"]

    @staticmethod
    def create(pose: PlanarPose) -> "JaxConstantPlanarPoseTrajectory":
        """Creates a trajectory that stays at `pose`."""
        return JaxConstantPlanarPoseTrajectory(jnp.array(pose))

    def query(self, times: Times) -> JaxPlanarPoseReference:
        rest = JaxPlanarPoseCoordinates.wrap(jnp.zeros((len(times), 3)))

        return JaxPlanarPoseReference.create(
            poses=JaxPlanarPoseCoordinates.wrap(jnp.tile(self.pose, (len(times), 1))),
            velocities=rest,
            accelerations=rest,
        )


@dataclass(kw_only=True, frozen=True)
class JaxCircularPlanarPoseTrajectory(JaxPlanarPoseTrajectory):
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
    ) -> "JaxCircularPlanarPoseTrajectory":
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

        return JaxCircularPlanarPoseTrajectory(
            center=center,
            radius=radius,
            angular_frequency=2.0 * jnp.pi / period,
            phase=phase,
            angle=angle,
        )

    def query(self, times: Times) -> JaxPlanarPoseReference:
        position_angle = self.angular_frequency * jnp.asarray(times) + self.phase

        return JaxPlanarPoseReference.create(
            poses=self._poses_at(position_angle),
            velocities=self._velocities_at(position_angle),
            accelerations=self._accelerations_at(position_angle),
        )

    def _poses_at(
        self, position_angle: Float[JaxArray, " T"]
    ) -> JaxPlanarPoseCoordinates:
        center_x, center_y = self.center

        return JaxPlanarPoseCoordinates.create(
            x=center_x + self.radius * jnp.cos(position_angle),
            y=center_y + self.radius * jnp.sin(position_angle),
            angle=jnp.full_like(position_angle, self.angle),
        )

    def _velocities_at(
        self, position_angle: Float[JaxArray, " T"]
    ) -> JaxPlanarPoseCoordinates:
        speed = self.radius * self.angular_frequency

        return JaxPlanarPoseCoordinates.create(
            x=-speed * jnp.sin(position_angle),
            y=speed * jnp.cos(position_angle),
            angle=jnp.zeros_like(position_angle),
        )

    def _accelerations_at(
        self, position_angle: Float[JaxArray, " T"]
    ) -> JaxPlanarPoseCoordinates:
        centripetal = self.radius * self.angular_frequency**2

        return JaxPlanarPoseCoordinates.create(
            x=-centripetal * jnp.cos(position_angle),
            y=-centripetal * jnp.sin(position_angle),
            angle=jnp.zeros_like(position_angle),
        )


@dataclass(kw_only=True, frozen=True)
class JaxMinimumJerkPlanarPoseTrajectory(JaxPlanarPoseTrajectory):
    """A trajectory in which each coordinate of the pose changes from a start value to
    an end value with a minimum-jerk profile. The motion starts and ends at rest."""

    start: Float[JaxArray, " 3"]
    change: Float[JaxArray, " 3"]
    start_time: float
    duration: float

    @staticmethod
    def create(
        *,
        start: PlanarPose,
        end: PlanarPose,
        start_time: float = 0.0,
        duration: float,
    ) -> "JaxMinimumJerkPlanarPoseTrajectory":
        """Creates a minimum-jerk trajectory. The trajectory stays at `start` before
        `start_time`, and at `end` after the motion.

        Args:
            start: The pose before the motion.
            end: The pose after the motion.
            start_time: The time at which the motion starts, in s.
            duration: The duration of the motion, in s.
        """
        assert duration > 0.0, f"The duration must be positive, found {duration}."

        return JaxMinimumJerkPlanarPoseTrajectory(
            start=jnp.array(start),
            change=jnp.array(end) - jnp.array(start),
            start_time=start_time,
            duration=duration,
        )

    def query(self, times: Times) -> JaxPlanarPoseReference:
        progress = self._progress_at(jnp.asarray(times))

        return JaxPlanarPoseReference.create(
            poses=JaxPlanarPoseCoordinates.wrap(
                self.start + self.change * minimum_jerk.profile(progress)
            ),
            velocities=JaxPlanarPoseCoordinates.wrap(
                self.change * minimum_jerk.rate(progress) / self.duration
            ),
            accelerations=JaxPlanarPoseCoordinates.wrap(
                self.change * minimum_jerk.rate_change(progress) / self.duration**2
            ),
        )

    def _progress_at(self, times: Float[JaxArray, " T"]) -> Float[JaxArray, "T 1"]:
        return jnp.clip((times[:, None] - self.start_time) / self.duration, 0.0, 1.0)


@dataclass(kw_only=True, frozen=True)
class JaxSinusoidalPlanarPoseTrajectory(JaxPlanarPoseTrajectory):
    """A trajectory in which each coordinate of the pose oscillates about a center
    pose, as `center + amplitude * sin(2π t / period + phase)`."""

    center: Float[JaxArray, " 3"]
    amplitude: Float[JaxArray, " 3"]
    angular_frequency: float
    phase: float

    @staticmethod
    def create(
        *,
        center: PlanarPose,
        amplitude: PlanarAmplitude,
        period: float,
        phase: float = 0.0,
    ) -> "JaxSinusoidalPlanarPoseTrajectory":
        """Creates a sinusoidal trajectory.

        Args:
            center: The pose that the trajectory oscillates about.
            amplitude: The amplitude of each coordinate of the pose.
            period: The duration of one oscillation, in s.
            phase: The phase at time zero, in rad.
        """
        assert period > 0.0, f"The period must be positive, found {period}."

        return JaxSinusoidalPlanarPoseTrajectory(
            center=jnp.array(center),
            amplitude=jnp.array(amplitude),
            angular_frequency=2.0 * jnp.pi / period,
            phase=phase,
        )

    def query(self, times: Times) -> JaxPlanarPoseReference:
        oscillation_angle = (
            self.angular_frequency * jnp.asarray(times)[:, None] + self.phase
        )
        sine, cosine = jnp.sin(oscillation_angle), jnp.cos(oscillation_angle)

        return JaxPlanarPoseReference.create(
            poses=JaxPlanarPoseCoordinates.wrap(self.center + self.amplitude * sine),
            velocities=JaxPlanarPoseCoordinates.wrap(
                self.amplitude * self.angular_frequency * cosine
            ),
            accelerations=JaxPlanarPoseCoordinates.wrap(
                -self.amplitude * self.angular_frequency**2 * sine
            ),
        )


@dataclass(frozen=True)
class JaxSummedPlanarPoseTrajectory(JaxPlanarPoseTrajectory):
    """The sum of several trajectories. The poses, velocities and accelerations are
    added coordinate by coordinate."""

    trajectories: tuple[JaxPlanarPoseTrajectory, ...]

    @staticmethod
    def create(
        trajectories: Sequence[JaxPlanarPoseTrajectory],
    ) -> "JaxSummedPlanarPoseTrajectory":
        """Creates a trajectory that adds `trajectories`, which must not be empty."""
        assert len(trajectories) > 0, "A sum needs at least one trajectory."

        return JaxSummedPlanarPoseTrajectory(tuple(trajectories))

    def query(self, times: Times) -> JaxPlanarPoseReference:
        references = [trajectory.query(times) for trajectory in self.trajectories]

        return JaxPlanarPoseReference.create(
            poses=sum_of([reference.poses() for reference in references]),
            velocities=sum_of([reference.velocities() for reference in references]),
            accelerations=sum_of(
                [reference.accelerations() for reference in references]
            ),
        )


class minimum_jerk:
    @staticmethod
    def profile(progress: Float[JaxArray, "T 1"]) -> Float[JaxArray, "T 1"]:
        return 10 * progress**3 - 15 * progress**4 + 6 * progress**5

    @staticmethod
    def rate(progress: Float[JaxArray, "T 1"]) -> Float[JaxArray, "T 1"]:
        return 30 * progress**2 - 60 * progress**3 + 30 * progress**4

    @staticmethod
    def rate_change(progress: Float[JaxArray, "T 1"]) -> Float[JaxArray, "T 1"]:
        return 60 * progress - 180 * progress**2 + 120 * progress**3


def sum_of(coordinates: Sequence[JaxPlanarPoseCoordinates]) -> JaxPlanarPoseCoordinates:
    return JaxPlanarPoseCoordinates.wrap(
        jnp.sum(jnp.stack([part.array for part in coordinates]), axis=0)
    )
