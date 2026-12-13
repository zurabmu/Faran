from dataclasses import dataclass

from faran.types import (
    NumPyTime,
    PlanarVelocity,
    PlanarPose,
    PlanarPoint,
    jaxtyped,
    Array,
    NumPyPlanarPoseReference,
    PlanarPoseTrajectory,
    SerialMotionProvider,
    SerialExternalMotion,
    SerialFollowingMotion,
)
from faran.models.serial.common import pose_from, velocity_from
from faran.models.serial.basic.chain import NumPySerialMount
from faran.models.serial.basic.frames import (
    Frame,
    MountFrames,
    frame_of_coordinates,
    offset_by,
)
from faran.models.serial.basic.integration import (
    NumPySerialIntegrationScheme,
    Integration,
)

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class NumPySerialAccelerationSequence:
    """Planar acceleration per time step, in m/s² and rad/s². The angular acceleration
    is counterclockwise."""

    x: Float[Array, " T"]
    y: Float[Array, " T"]
    angular: Float[Array, " T"]

    @staticmethod
    def create(
        *,
        x: Float[Array, " T"],
        y: Float[Array, " T"],
        angular: Float[Array, " T"],
    ) -> "NumPySerialAccelerationSequence":
        return NumPySerialAccelerationSequence(x=x, y=y, angular=angular)


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class NumPySerialMotion:
    """Planar motion of a link, given by the pose and velocity before the first time
    step and the acceleration in each time step. Positions are in m and angles in rad,
    counterclockwise from the x axis."""

    x: float
    y: float
    angle: float
    velocity_x: float
    velocity_y: float
    angular_velocity: float
    acceleration_x: Float[Array, " T"]
    acceleration_y: Float[Array, " T"]
    angular_acceleration: Float[Array, " T"]

    @staticmethod
    def create(
        *,
        pose: PlanarPose = PlanarPose.origin(),
        velocity: PlanarVelocity = PlanarVelocity.zero(),
        accelerations: NumPySerialAccelerationSequence,
    ) -> "NumPySerialMotion":
        """Creates a motion.

        Args:
            pose: Pose before the first time step.
            velocity: Velocity before the first time step.
            accelerations: Acceleration in each time step.
        """
        return NumPySerialMotion(
            x=pose.x,
            y=pose.y,
            angle=pose.angle,
            velocity_x=velocity.x,
            velocity_y=velocity.y,
            angular_velocity=velocity.angular,
            acceleration_x=accelerations.x,
            acceleration_y=accelerations.y,
            angular_acceleration=accelerations.angular,
        )

    @staticmethod
    def at_rest(
        *, horizon: int, pose: PlanarPose = PlanarPose.origin()
    ) -> "NumPySerialMotion":
        """Returns the motion of a link at rest at the pose."""
        zeros = np.zeros(horizon)

        return NumPySerialMotion.create(
            pose=pose,
            accelerations=NumPySerialAccelerationSequence.create(
                x=zeros, y=zeros, angular=zeros
            ),
        )

    @property
    def horizon(self) -> int:
        return self.acceleration_x.shape[0]


@dataclass
class NumPySerialExternalMotion(SerialExternalMotion[NumPySerialMotion]):
    """Provides the motion that was set last, by `create` or `replace`."""

    motion: NumPySerialMotion

    @staticmethod
    def create(motion: NumPySerialMotion) -> "NumPySerialExternalMotion":
        return NumPySerialExternalMotion(motion)

    def __call__(self) -> NumPySerialMotion:
        return self.motion

    def replace(self, motion: NumPySerialMotion) -> None:
        self.motion = motion


@dataclass(kw_only=True)
class NumPySerialFollowingMotion(SerialFollowingMotion[NumPySerialMotion]):
    """Provides a motion that follows a trajectory over a horizon. Before the first call
    of `start_at`, the horizon starts at step 0.

    The pose and the velocity before the first time step are the pose and the velocity
    of the trajectory at the start of the horizon. The acceleration in each time step is
    the average acceleration of the trajectory over the time step, so the velocity at
    the end of each time step is the velocity of the trajectory.
    """

    trajectory: PlanarPoseTrajectory[NumPyPlanarPoseReference]
    horizon: int
    time: NumPyTime
    motion: NumPySerialMotion

    @staticmethod
    def create(
        trajectory: PlanarPoseTrajectory[NumPyPlanarPoseReference],
        *,
        horizon: int,
        time: NumPyTime,
    ) -> "NumPySerialFollowingMotion":
        """Creates a motion that follows `trajectory`.

        Args:
            horizon: The number of time steps of the provided motion.
            time: The time configuration of the chain.
        """
        assert horizon > 0, f"The horizon must be positive, found {horizon}."

        return NumPySerialFollowingMotion(
            trajectory=trajectory,
            horizon=horizon,
            time=time,
            motion=motion_following(trajectory, start=0, horizon=horizon, time=time),
        )

    def __call__(self) -> NumPySerialMotion:
        return self.motion

    def start_at(self, *, step: int) -> None:
        self.motion = motion_following(
            self.trajectory, start=step, horizon=self.horizon, time=self.time
        )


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
            point=PlanarPoint.origin(),
            horizon=horizon,
            integration_scheme=integration_scheme,
        )


@dataclass(kw_only=True, frozen=True)
class NumPySerialMovingMount(NumPySerialMount):
    """Mounts the chain on a base that moves as a motion provider prescribes."""

    motion: SerialMotionProvider[NumPySerialMotion]
    point: PlanarPoint

    @staticmethod
    def create(
        *,
        motion: SerialMotionProvider[NumPySerialMotion],
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> "NumPySerialMovingMount":
        """Creates a moving mount.

        Args:
            motion: Provides the motion of the mount over at least the simulated
                horizon.
            point: The point on the mount at which `motion` provides the motion of
                the mount. The point is given in the frame of the mount.
        """
        return NumPySerialMovingMount(motion=motion, point=point)

    def mount_frames(
        self, *, horizon: int, integration_scheme: NumPySerialIntegrationScheme
    ) -> MountFrames:
        motion = self.motion()

        assert motion.horizon >= horizon, (
            f"The mount motion must cover the simulated horizon. Expected at least "
            f"{horizon} time steps, found {motion.horizon}."
        )

        return integrated_mount_frames(
            motion,
            point=self.point,
            horizon=horizon,
            integration_scheme=integration_scheme,
        )


def motion_following(
    trajectory: PlanarPoseTrajectory[NumPyPlanarPoseReference],
    *,
    start: int,
    horizon: int,
    time: NumPyTime,
) -> NumPySerialMotion:
    reference = trajectory.query(time.at(start + np.arange(horizon + 1)))
    velocities = reference.velocities()
    accelerations = np.diff(velocities.array, axis=0) / time.step_size

    return NumPySerialMotion.create(
        pose=pose_from(reference.poses()),
        velocity=velocity_from(velocities),
        accelerations=NumPySerialAccelerationSequence.create(
            x=accelerations[:, 0], y=accelerations[:, 1], angular=accelerations[:, 2]
        ),
    )


def integrated_mount_frames(
    motion: NumPySerialMotion,
    *,
    point: PlanarPoint,
    horizon: int,
    integration_scheme: NumPySerialIntegrationScheme,
) -> MountFrames:
    integration = integrated_motion(
        motion, horizon=horizon, integration_scheme=integration_scheme
    )

    return MountFrames(
        evaluations=mount_frame_of(evaluation_frames(integration), point=point),
        step_ends=mount_frame_of(step_end_frames(integration), point=point),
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
        positions=np.array([[motion.x], [motion.y], [motion.angle]]),
        velocities=np.array(
            [[motion.velocity_x], [motion.velocity_y], [motion.angular_velocity]]
        ),
        horizon=horizon,
        accelerations=accelerations,
    )


def mount_frame_of(frame_at_point: Frame, *, point: PlanarPoint) -> Frame:
    x, y = point

    return offset_by(frame_at_point, offset=(-x, -y))


def evaluation_frames(integration: Integration) -> Frame:
    return frame_of_coordinates(
        np.concatenate(
            [integration.positions, integration.velocities, integration.accelerations],
            axis=2,
        )
    )


def step_end_frames(integration: Integration) -> Frame:
    return frame_of_coordinates(
        np.concatenate(
            [
                integration.step_positions,
                integration.step_velocities,
                integration.accelerations[:, -1],
            ],
            axis=1,
        )
    )
