from typing import Protocol, Sequence
from dataclasses import dataclass

from faran.types import (
    Array,
    JaxPoseComponents,
    JaxPoseReference,
    PoseTrajectory,
    PlanarPose,
)

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp

type Times = Float[Array, " T"] | Float[JaxArray, " T"]


class JaxPoseTrajectory(PoseTrajectory[JaxPoseReference], Protocol):
    def query(self, times: Times) -> JaxPoseReference:
        """Returns the poses, velocities and accelerations of the trajectory at the
        given times, in s. The times can be NumPy or JAX arrays."""
        ...


@dataclass(frozen=True)
class JaxConstantPoseTrajectory(JaxPoseTrajectory):
    """A trajectory with the same pose at all times."""

    pose: Float[JaxArray, " 3"]

    @staticmethod
    def create(pose: PlanarPose) -> "JaxConstantPoseTrajectory":
        """Creates a trajectory that stays at `pose` (x, y, angle), in m and rad."""
        return JaxConstantPoseTrajectory(jnp.array(pose))

    def query(self, times: Times) -> JaxPoseReference:
        rest = JaxPoseComponents.wrap(jnp.zeros((len(times), 3)))

        return JaxPoseReference.create(
            poses=JaxPoseComponents.wrap(jnp.tile(self.pose, (len(times), 1))),
            velocities=rest,
            accelerations=rest,
        )


@dataclass(kw_only=True, frozen=True)
class JaxCircularPoseTrajectory(JaxPoseTrajectory):
    """A trajectory whose position moves counterclockwise around a circle at constant
    speed, with the same angle at all times."""

    center: tuple[float, float]
    radius: float
    angular_frequency: float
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
    ) -> "JaxCircularPoseTrajectory":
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

        return JaxCircularPoseTrajectory(
            center=center,
            radius=radius,
            angular_frequency=2.0 * jnp.pi / period,
            phase=phase,
            angle=angle,
        )

    def query(self, times: Times) -> JaxPoseReference:
        position_angle = self.angular_frequency * jnp.asarray(times) + self.phase

        return JaxPoseReference.create(
            poses=self._poses_at(position_angle),
            velocities=self._velocities_at(position_angle),
            accelerations=self._accelerations_at(position_angle),
        )

    def _poses_at(self, position_angle: Float[JaxArray, " T"]) -> JaxPoseComponents:
        center_x, center_y = self.center

        return JaxPoseComponents.create(
            x=center_x + self.radius * jnp.cos(position_angle),
            y=center_y + self.radius * jnp.sin(position_angle),
            angle=jnp.full_like(position_angle, self.angle),
        )

    def _velocities_at(
        self, position_angle: Float[JaxArray, " T"]
    ) -> JaxPoseComponents:
        speed = self.radius * self.angular_frequency

        return JaxPoseComponents.create(
            x=-speed * jnp.sin(position_angle),
            y=speed * jnp.cos(position_angle),
            angle=jnp.zeros_like(position_angle),
        )

    def _accelerations_at(
        self, position_angle: Float[JaxArray, " T"]
    ) -> JaxPoseComponents:
        centripetal = self.radius * self.angular_frequency**2

        return JaxPoseComponents.create(
            x=-centripetal * jnp.cos(position_angle),
            y=-centripetal * jnp.sin(position_angle),
            angle=jnp.zeros_like(position_angle),
        )


@dataclass(kw_only=True, frozen=True)
class JaxMinimumJerkPoseTrajectory(JaxPoseTrajectory):
    """A trajectory in which each component of the pose changes from a start value to
    an end value with a minimum-jerk profile, which starts and ends at rest."""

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
    ) -> "JaxMinimumJerkPoseTrajectory":
        """Creates a minimum-jerk trajectory. The trajectory stays at `start` before
        `start_time`, and at `end` after the motion.

        Args:
            start: The pose (x, y, angle) before the motion, in m and rad.
            end: The pose (x, y, angle) after the motion, in m and rad.
            start_time: When the motion starts, in s.
            duration: Duration of the motion, in s.
        """
        assert duration > 0.0, f"The duration must be positive, found {duration}."

        return JaxMinimumJerkPoseTrajectory(
            start=jnp.array(start),
            change=jnp.array(end) - jnp.array(start),
            start_time=start_time,
            duration=duration,
        )

    def query(self, times: Times) -> JaxPoseReference:
        progress = self._progress_at(jnp.asarray(times))

        return JaxPoseReference.create(
            poses=JaxPoseComponents.wrap(
                self.start + self.change * minimum_jerk.profile(progress)
            ),
            velocities=JaxPoseComponents.wrap(
                self.change * minimum_jerk.rate(progress) / self.duration
            ),
            accelerations=JaxPoseComponents.wrap(
                self.change * minimum_jerk.rate_change(progress) / self.duration**2
            ),
        )

    def _progress_at(self, times: Float[JaxArray, " T"]) -> Float[JaxArray, "T 1"]:
        return jnp.clip((times[:, None] - self.start_time) / self.duration, 0.0, 1.0)


@dataclass(kw_only=True, frozen=True)
class JaxSinusoidalPoseTrajectory(JaxPoseTrajectory):
    """A trajectory in which each component of the pose oscillates about a center
    pose, as `center + amplitude * sin(2π t / period + phase)`."""

    center: Float[JaxArray, " 3"]
    amplitude: Float[JaxArray, " 3"]
    angular_frequency: float
    phase: float

    @staticmethod
    def create(
        *,
        center: PlanarPose,
        amplitude: PlanarPose,
        period: float,
        phase: float = 0.0,
    ) -> "JaxSinusoidalPoseTrajectory":
        """Creates a sinusoidal trajectory.

        Args:
            center: The pose (x, y, angle) that the trajectory oscillates about, in m
                and rad.
            amplitude: Amplitude of each component of the pose, in m and rad.
            period: Duration of one oscillation, in s.
            phase: Phase at time zero, in rad.
        """
        assert period > 0.0, f"The period must be positive, found {period}."

        return JaxSinusoidalPoseTrajectory(
            center=jnp.array(center),
            amplitude=jnp.array(amplitude),
            angular_frequency=2.0 * jnp.pi / period,
            phase=phase,
        )

    def query(self, times: Times) -> JaxPoseReference:
        oscillation_angle = (
            self.angular_frequency * jnp.asarray(times)[:, None] + self.phase
        )
        sine, cosine = jnp.sin(oscillation_angle), jnp.cos(oscillation_angle)

        return JaxPoseReference.create(
            poses=JaxPoseComponents.wrap(self.center + self.amplitude * sine),
            velocities=JaxPoseComponents.wrap(
                self.amplitude * self.angular_frequency * cosine
            ),
            accelerations=JaxPoseComponents.wrap(
                -self.amplitude * self.angular_frequency**2 * sine
            ),
        )


@dataclass(frozen=True)
class JaxSummedPoseTrajectory(JaxPoseTrajectory):
    """The sum of several trajectories. The poses, velocities and accelerations are
    added component by component."""

    trajectories: tuple[JaxPoseTrajectory, ...]

    @staticmethod
    def create(
        trajectories: Sequence[JaxPoseTrajectory],
    ) -> "JaxSummedPoseTrajectory":
        """Creates a trajectory that adds `trajectories`, which must not be empty."""
        assert len(trajectories) > 0, "A sum needs at least one trajectory."

        return JaxSummedPoseTrajectory(tuple(trajectories))

    def query(self, times: Times) -> JaxPoseReference:
        references = [trajectory.query(times) for trajectory in self.trajectories]

        return JaxPoseReference.create(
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


def sum_of(components: Sequence[JaxPoseComponents]) -> JaxPoseComponents:
    return JaxPoseComponents.wrap(
        jnp.sum(jnp.stack([part.array for part in components]), axis=0)
    )
