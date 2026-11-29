from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    SerialMotionProvider,
    SerialStoredMotion,
)
from faran.models.serial.basic.chain import NumPySerialMount
from faran.models.serial.basic.frames import Frame, MountFrames, frame_of_components
from faran.models.serial.basic.integration import (
    NumPySerialIntegrationScheme,
    Integration,
)
from faran.models.serial.common import assert_covers_horizon

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class NumPySerialMotion:
    """Planar motion of the mount or a link: its pose and velocity before the first time
    step, and its acceleration in each time step. Positions are in m and angles in rad,
    counterclockwise from the x axis. Each acceleration is held constant over its time
    step."""

    x: float
    y: float
    heading: float
    velocity_x: float
    velocity_y: float
    angular_velocity: float
    acceleration_x: Float[Array, " T"]
    acceleration_y: Float[Array, " T"]
    angular_acceleration: Float[Array, " T"]

    @staticmethod
    def create(
        *,
        x: float,
        y: float,
        heading: float,
        velocity_x: float,
        velocity_y: float,
        angular_velocity: float,
        acceleration_x: Float[Array, " T"],
        acceleration_y: Float[Array, " T"],
        angular_acceleration: Float[Array, " T"],
    ) -> "NumPySerialMotion":
        return NumPySerialMotion(
            x=float(x),
            y=float(y),
            heading=float(heading),
            velocity_x=float(velocity_x),
            velocity_y=float(velocity_y),
            angular_velocity=float(angular_velocity),
            acceleration_x=np.asarray(acceleration_x, dtype=float),
            acceleration_y=np.asarray(acceleration_y, dtype=float),
            angular_acceleration=np.asarray(angular_acceleration, dtype=float),
        )

    @staticmethod
    def at_rest(*, horizon: int) -> "NumPySerialMotion":
        """Returns a motion that stays at the origin for the given horizon."""
        zeros = np.zeros(horizon)

        return NumPySerialMotion.create(
            x=0.0,
            y=0.0,
            heading=0.0,
            velocity_x=0.0,
            velocity_y=0.0,
            angular_velocity=0.0,
            acceleration_x=zeros,
            acceleration_y=zeros,
            angular_acceleration=zeros,
        )

    @property
    def horizon(self) -> int:
        return self.acceleration_x.shape[0]


@dataclass
class NumPySerialStoredMotion(SerialStoredMotion[NumPySerialMotion]):
    """Provides the motion stored last."""

    motion: NumPySerialMotion

    @staticmethod
    def create(motion: NumPySerialMotion) -> "NumPySerialStoredMotion":
        return NumPySerialStoredMotion(motion)

    def __call__(self) -> NumPySerialMotion:
        return self.motion

    def replace(self, motion: NumPySerialMotion) -> None:
        self.motion = motion


@dataclass(frozen=True)
class NumPySerialFixedMount(NumPySerialMount):
    """Mounts the chain on the world frame."""

    @staticmethod
    def create() -> "NumPySerialFixedMount":
        return NumPySerialFixedMount()

    def mount_frames(
        self, *, horizon: int, integration_scheme: NumPySerialIntegrationScheme
    ) -> MountFrames:
        return integrated_mount_frames(
            NumPySerialMotion.at_rest(horizon=horizon),
            horizon=horizon,
            integration_scheme=integration_scheme,
        )


@dataclass(kw_only=True, frozen=True)
class NumPySerialMovingMount(NumPySerialMount):
    """Mounts the chain on a base that moves as its provider prescribes."""

    motion: SerialMotionProvider[NumPySerialMotion]

    @staticmethod
    def create(
        *, motion: SerialMotionProvider[NumPySerialMotion]
    ) -> "NumPySerialMovingMount":
        """Creates a moving mount.

        Args:
            motion: Provides the motion of the mount over at least the simulated
                horizon.
        """
        return NumPySerialMovingMount(motion=motion)

    def mount_frames(
        self, *, horizon: int, integration_scheme: NumPySerialIntegrationScheme
    ) -> MountFrames:
        motion = self.motion()

        assert_covers_horizon(
            name="mount motion",
            length=motion.horizon,
            horizon=horizon,
        )

        return integrated_mount_frames(
            motion, horizon=horizon, integration_scheme=integration_scheme
        )


def integrated_mount_frames(
    motion: NumPySerialMotion,
    *,
    horizon: int,
    integration_scheme: NumPySerialIntegrationScheme,
) -> MountFrames:
    integration = integrated_motion(
        motion, horizon=horizon, integration_scheme=integration_scheme
    )

    return MountFrames(
        evaluations=evaluation_frames(integration),
        step_ends=step_end_frames(integration),
    )


def integrated_motion(
    motion: NumPySerialMotion,
    *,
    horizon: int,
    integration_scheme: NumPySerialIntegrationScheme,
) -> Integration:
    def accelerations(
        positions: Float[Array, "3 1"],
        velocities: Float[Array, "3 1"],
        *,
        time_step: int,
        evaluation: int,
    ) -> Float[Array, "3 1"]:
        return step_accelerations[time_step][:, None]

    step_accelerations = np.stack(
        [motion.acceleration_x, motion.acceleration_y, motion.angular_acceleration],
        axis=1,
    )

    return integration_scheme.integrate(
        positions=np.array([[motion.x], [motion.y], [motion.heading]]),
        velocities=np.array(
            [[motion.velocity_x], [motion.velocity_y], [motion.angular_velocity]]
        ),
        horizon=horizon,
        accelerations=accelerations,
    )


def evaluation_frames(integration: Integration) -> Frame:
    return frame_of_components(
        np.concatenate(
            [integration.positions, integration.velocities, integration.accelerations],
            axis=2,
        )
    )


def step_end_frames(integration: Integration) -> Frame:
    return frame_of_components(
        np.concatenate(
            [
                integration.step_positions,
                integration.step_velocities,
                integration.accelerations[:, -1],
            ],
            axis=1,
        )
    )
