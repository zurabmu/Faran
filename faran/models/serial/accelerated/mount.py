from dataclasses import dataclass, replace

from faran.types import (
    JaxTime,
    PlanarVelocity,
    PlanarPose,
    PlanarPoint,
    jaxtyped,
    pytree,
    Array,
    JaxPlanarPoseReference,
    PlanarPoseTrajectory,
    SerialMotionProvider,
    SerialExternalMotion,
    SerialFollowingMotion,
)
from faran.models.serial.common import pose_from, velocity_from
from faran.models.serial.accelerated.chain import JaxSerialMount
from faran.models.serial.accelerated.frames import (
    Frame,
    MountFrames,
    frame_of_coordinates,
    offset_by,
)
from faran.models.serial.accelerated.integration import (
    JaxSerialIntegrationScheme,
    Integration,
)

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp
import numpy as np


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
    """Planar motion of a link, given by the pose and velocity before the first time
    step and the acceleration in each time step. Positions are in m and angles in rad,
    counterclockwise from the x axis."""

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
    """Provides the motion that was set last, by `create` or `replace`.

    Inside a compiled planner step, the provider returns the motion that was set before
    the step.
    """

    motion: pytree.Variable[JaxSerialMotion]

    @staticmethod
    def create(motion: JaxSerialMotion) -> "JaxSerialExternalMotion":
        return JaxSerialExternalMotion(pytree.variable(motion))

    def __call__(self) -> JaxSerialMotion:
        return self.motion.get()

    def replace(self, motion: JaxSerialMotion) -> None:
        self.motion.set(motion)


@dataclass(kw_only=True, frozen=True)
class JaxSerialFollowingMotion(SerialFollowingMotion[JaxSerialMotion]):
    """Provides a motion that follows a trajectory over a horizon. Before the first call
    of `start_at`, the horizon starts at step 0. Inside a compiled planner step, the
    horizon starts at the step that was passed to `start_at` before the step.

    The pose and the velocity before the first time step are the pose and the velocity
    of the trajectory at the start of the horizon. The acceleration in each time step is
    the average acceleration of the trajectory over the time step, so the velocity at
    the end of each time step is the velocity of the trajectory.
    """

    trajectory: PlanarPoseTrajectory[JaxPlanarPoseReference]
    horizon: int
    time: JaxTime
    motion: pytree.Variable[JaxSerialMotion]

    @staticmethod
    def create(
        trajectory: PlanarPoseTrajectory[JaxPlanarPoseReference],
        *,
        horizon: int,
        time: JaxTime,
    ) -> "JaxSerialFollowingMotion":
        """Creates a motion that follows `trajectory`.

        Args:
            horizon: The number of time steps of the provided motion.
            time: The time configuration of the chain.
        """
        assert horizon > 0, f"The horizon must be positive, found {horizon}."

        return JaxSerialFollowingMotion(
            trajectory=trajectory,
            horizon=horizon,
            time=time,
            motion=pytree.variable(
                motion_following(trajectory, start=0, horizon=horizon, time=time)
            ),
        )

    def __call__(self) -> JaxSerialMotion:
        return self.motion.get()

    def start_at(self, *, step: int) -> None:
        self.motion.set(
            motion_following(
                self.trajectory, start=step, horizon=self.horizon, time=self.time
            )
        )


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
            point=PlanarPoint.origin(),
            integration_scheme=integration_scheme,
        )


@dataclass(kw_only=True, frozen=True)
class JaxSerialMovingMount(JaxSerialMount):
    """Mounts the chain on a base that moves as a motion provider prescribes."""

    motion: SerialMotionProvider[JaxSerialMotion]
    point: PlanarPoint

    @staticmethod
    def create(
        *,
        motion: SerialMotionProvider[JaxSerialMotion],
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> "JaxSerialMovingMount":
        """Creates a moving mount.

        Args:
            motion: Provides the motion of the mount over at least the simulated
                horizon.
            point: The point on the mount at which `motion` provides the motion of
                the mount. The point is given in the frame of the mount.
        """
        return JaxSerialMovingMount(motion=motion, point=point)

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
            point=self.point,
            integration_scheme=integration_scheme,
        )


def motion_following(
    trajectory: PlanarPoseTrajectory[JaxPlanarPoseReference],
    *,
    start: int,
    horizon: int,
    time: JaxTime,
) -> JaxSerialMotion:
    reference = trajectory.query(time.at(start + np.arange(horizon + 1)))
    velocities = reference.velocities()
    accelerations = jnp.diff(velocities.array, axis=0) / time.step_size_array

    return JaxSerialMotion.create(
        pose=pose_from(reference.poses()),
        velocity=velocity_from(velocities),
        accelerations=JaxSerialAccelerationSequence.create(
            x=accelerations[:, 0], y=accelerations[:, 1], angular=accelerations[:, 2]
        ),
    )


@jax.jit
def integrated_mount_frames(
    motion: JaxSerialMotion,
    *,
    point: PlanarPoint,
    integration_scheme: JaxSerialIntegrationScheme,
) -> MountFrames:
    integration = integrated_motion(motion, integration_scheme=integration_scheme)

    return MountFrames(
        evaluations=mount_frame_of(evaluation_frames(integration), point=point),
        step_ends=mount_frame_of(step_end_frames(integration), point=point),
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


def mount_frame_of(frame_at_point: Frame, *, point: PlanarPoint) -> Frame:
    x, y = point

    return offset_by(frame_at_point, offset=(-x, -y))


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
