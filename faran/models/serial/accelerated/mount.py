from dataclasses import dataclass, replace

from faran.types import (
    PlanarVelocity,
    PlanarPose,
    jaxtyped,
    pytree,
    Array,
    SerialMotionProvider,
    SerialExternalMotion,
)
from faran.models.serial.accelerated.chain import JaxSerialMount
from faran.models.serial.accelerated.frames import (
    Frame,
    MountFrames,
    frame_of_coordinates,
)
from faran.models.serial.accelerated.integration import (
    JaxSerialIntegrationScheme,
    Integration,
)

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


@jaxtyped
@pytree
@dataclass(kw_only=True, frozen=True)
class JaxSerialAccelerationSequence:
    """Planar acceleration per time step, in m/s² and rad/s². The angular acceleration
    is counterclockwise."""

    x: Float[JaxArray, " T"]
    y: Float[JaxArray, " T"]
    angular: Float[JaxArray, " T"]

    @staticmethod
    def create(
        *,
        x: Float[Array, " T"] | Float[JaxArray, " T"],
        y: Float[Array, " T"] | Float[JaxArray, " T"],
        angular: Float[Array, " T"] | Float[JaxArray, " T"],
    ) -> "JaxSerialAccelerationSequence":
        return JaxSerialAccelerationSequence(
            x=jnp.asarray(x, dtype=float),
            y=jnp.asarray(y, dtype=float),
            angular=jnp.asarray(angular, dtype=float),
        )


@jaxtyped
@pytree
@dataclass(kw_only=True, frozen=True)
class JaxSerialMotion:
    """Planar motion of the mount or a link, given by the pose and velocity before the
    first time step and the acceleration in each time step. Positions are in m and
    angles in rad, counterclockwise from the x axis. Each acceleration is held constant
    over the time step."""

    x: Float[JaxArray, ""]
    y: Float[JaxArray, ""]
    angle: Float[JaxArray, ""]
    velocity_x: Float[JaxArray, ""]
    velocity_y: Float[JaxArray, ""]
    angular_velocity: Float[JaxArray, ""]
    acceleration_x: Float[JaxArray, " T"]
    acceleration_y: Float[JaxArray, " T"]
    angular_acceleration: Float[JaxArray, " T"]

    @staticmethod
    def create(
        *,
        pose: PlanarPose = PlanarPose.origin(),
        velocity: PlanarVelocity = PlanarVelocity.zero(),
        accelerations: JaxSerialAccelerationSequence,
    ) -> "JaxSerialMotion":
        """Creates a motion.

        Args:
            pose: Pose before the first time step.
            velocity: Velocity before the first time step.
            accelerations: Acceleration in each time step.
        """
        return JaxSerialMotion(
            x=jnp.asarray(pose.x, dtype=float),
            y=jnp.asarray(pose.y, dtype=float),
            angle=jnp.asarray(pose.angle, dtype=float),
            velocity_x=jnp.asarray(velocity.x, dtype=float),
            velocity_y=jnp.asarray(velocity.y, dtype=float),
            angular_velocity=jnp.asarray(velocity.angular, dtype=float),
            acceleration_x=accelerations.x,
            acceleration_y=accelerations.y,
            angular_acceleration=accelerations.angular,
        )

    @staticmethod
    def at_rest(
        *, horizon: int, pose: PlanarPose = PlanarPose.origin()
    ) -> "JaxSerialMotion":
        """Returns the motion of a link at rest at the pose."""
        zeros = jnp.zeros(horizon)

        return JaxSerialMotion.create(
            pose=pose,
            accelerations=JaxSerialAccelerationSequence.create(
                x=zeros, y=zeros, angular=zeros
            ),
        )

    @property
    def horizon(self) -> int:
        return self.acceleration_x.shape[0]


@dataclass(frozen=True)
class JaxSerialExternalMotion(SerialExternalMotion[JaxSerialMotion]):
    """Provides the motion given last. Inside compiled planner steps, it provides
    the motion given before the step."""

    motion: pytree.Variable[JaxSerialMotion]

    @staticmethod
    def create(motion: JaxSerialMotion) -> "JaxSerialExternalMotion":
        return JaxSerialExternalMotion(pytree.variable(motion))

    def __call__(self) -> JaxSerialMotion:
        return self.motion.get()

    def replace(self, motion: JaxSerialMotion) -> None:
        self.motion.set(motion)


@dataclass(frozen=True)
class JaxSerialFixedMount(JaxSerialMount):
    """Mounts the chain on the world frame."""

    @staticmethod
    def create() -> "JaxSerialFixedMount":
        return JaxSerialFixedMount()

    def mount_frames(
        self, *, horizon: int, integration_scheme: JaxSerialIntegrationScheme
    ) -> MountFrames:
        return integrated_mount_frames(
            JaxSerialMotion.at_rest(horizon=horizon),
            integration_scheme=integration_scheme,
        )


@dataclass(kw_only=True, frozen=True)
class JaxSerialMovingMount(JaxSerialMount):
    """Mounts the chain on a base that moves as a motion provider prescribes."""

    motion: SerialMotionProvider[JaxSerialMotion]

    @staticmethod
    def create(
        *, motion: SerialMotionProvider[JaxSerialMotion]
    ) -> "JaxSerialMovingMount":
        """Creates a moving mount.

        Args:
            motion: Provides the motion of the mount over at least the simulated
                horizon.
        """
        return JaxSerialMovingMount(motion=motion)

    def mount_frames(
        self, *, horizon: int, integration_scheme: JaxSerialIntegrationScheme
    ) -> MountFrames:
        motion = self.motion()

        assert motion.horizon >= horizon, (
            f"The mount motion must cover the simulated horizon. Expected at least "
            f"{horizon} time steps, found {motion.horizon}."
        )

        return integrated_mount_frames(
            replace(
                motion,
                acceleration_x=motion.acceleration_x[:horizon],
                acceleration_y=motion.acceleration_y[:horizon],
                angular_acceleration=motion.angular_acceleration[:horizon],
            ),
            integration_scheme=integration_scheme,
        )


@jax.jit(static_argnames=("integration_scheme",))
def integrated_mount_frames(
    motion: JaxSerialMotion, *, integration_scheme: JaxSerialIntegrationScheme
) -> MountFrames:
    integration = integrated_motion(motion, integration_scheme=integration_scheme)

    return MountFrames(
        evaluations=evaluation_frames(integration),
        step_ends=step_end_frames(integration),
    )


def integrated_motion(
    motion: JaxSerialMotion, *, integration_scheme: JaxSerialIntegrationScheme
) -> Integration:
    def given_accelerations(
        positions: Float[JaxArray, "3 1"],
        velocities: Float[JaxArray, "3 1"],
        step: Float[JaxArray, "3 1"],
        evaluation: tuple[()],
    ) -> Float[JaxArray, "3 1"]:
        return step

    return integration_scheme.integrate(
        jnp.stack([motion.x, motion.y, motion.angle])[:, None],
        jnp.stack([motion.velocity_x, motion.velocity_y, motion.angular_velocity])[
            :, None
        ],
        steps=jnp.stack(
            [
                motion.acceleration_x,
                motion.acceleration_y,
                motion.angular_acceleration,
            ],
            axis=1,
        )[:, :, None],
        evaluations=(),
        accelerations=given_accelerations,
    )


def evaluation_frames(integration: Integration) -> Frame:
    return frame_of_coordinates(
        jnp.concatenate(
            [integration.positions, integration.velocities, integration.accelerations],
            axis=2,
        )
    )


def step_end_frames(integration: Integration) -> Frame:
    return frame_of_coordinates(
        jnp.concatenate(
            [
                integration.step_positions,
                integration.step_velocities,
                integration.accelerations[:, -1],
            ],
            axis=1,
        )
    )
