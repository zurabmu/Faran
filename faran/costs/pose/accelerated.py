from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    pytree,
    ControlInputBatch,
    CostFunction,
    JaxCosts,
    JaxPlanarFrameExtractor,
    JaxPlanarPoseReference,
    PoseReferenceProvider,
    StoredPoseReference,
)
from faran.states import JaxSimpleCosts

from jaxtyping import Array as JaxArray, Float, Scalar

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class JaxStoredPoseReference(StoredPoseReference[JaxPlanarPoseReference]):
    """Provides the reference stored last. Inside compiled planner steps, it provides
    the reference stored before the step."""

    reference: pytree.Variable[JaxPlanarPoseReference]

    @staticmethod
    def create(reference: JaxPlanarPoseReference) -> "JaxStoredPoseReference":
        return JaxStoredPoseReference(pytree.variable(reference))

    def __call__(self) -> JaxPlanarPoseReference:
        return self.reference.get()

    def replace(self, reference: JaxPlanarPoseReference) -> None:
        self.reference.set(reference)


@dataclass(kw_only=True, frozen=True)
class JaxPoseTrackingCost[StateBatchT](
    CostFunction[ControlInputBatch, StateBatchT, JaxCosts]
):
    """Penalizes the deviation of a planar frame from a reference pose, velocity and
    acceleration."""

    reference: PoseReferenceProvider[JaxPlanarPoseReference]
    frame: JaxPlanarFrameExtractor[StateBatchT]
    time_step_size: float
    position_weights: tuple[float, float]
    angle_weight: float
    velocity_weights: tuple[float, float, float]
    acceleration_weights: tuple[float, float, float]
    tolerance: float

    @staticmethod
    def create[S](
        *,
        reference: PoseReferenceProvider[JaxPlanarPoseReference],
        frame: JaxPlanarFrameExtractor[S],
        time_step_size: float,
        position_weights: tuple[float, float] = (0.0, 0.0),
        angle_weight: float = 0.0,
        velocity_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
        acceleration_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
        tolerance: float = 0.0,
    ) -> "JaxPoseTrackingCost[S]":
        """Creates a pose tracking cost implemented with JAX.

        Args:
            reference: Provides the reference for at least the planning horizon.
            frame: Extracts the tracked frame from the states.
            time_step_size: Duration of a time step, in s. The acceleration of a time
                step is the change of the velocity over it, so the acceleration of the
                first time step is not penalized.
            position_weights: Weights of the squared position error along and across
                the x axis of the reference pose.
            angle_weight: Weight of `2 (1 - cos(angle error))`, which is close to the
                squared angle error for small errors.
            velocity_weights: Weights of the squared errors of the x, y and angular
                velocities.
            acceleration_weights: Weights of the squared errors of the x, y and angular
                accelerations.
            tolerance: Distance from the reference position, in m, within which the
                position error is not penalized. Beyond it, only the distance past the
                tolerance is.
        """
        assert time_step_size > 0.0, (
            f"The time step size must be positive, found {time_step_size}."
        )
        assert tolerance >= 0.0, (
            f"The tolerance must not be negative, found {tolerance}."
        )

        return JaxPoseTrackingCost(
            reference=reference,
            frame=frame,
            time_step_size=time_step_size,
            position_weights=position_weights,
            angle_weight=angle_weight,
            velocity_weights=velocity_weights,
            acceleration_weights=acceleration_weights,
            tolerance=tolerance,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> JaxCosts:
        poses = self.frame.poses(states)
        reference = self.reference()
        horizon = poses.shape[0]
        reference_horizon = reference.poses().array.shape[0]

        assert reference_horizon >= horizon, (
            f"The pose reference must cover the planning horizon. Expected at least "
            f"{horizon} time steps, found {reference_horizon}."
        )

        return JaxSimpleCosts(
            pose_tracking_cost(
                poses=poses,
                velocities=self.frame.velocities(states),
                reference_poses=reference.poses().array[:horizon, :, None],
                reference_velocities=reference.velocities().array[:horizon, :, None],
                reference_accelerations=reference.accelerations().array[
                    :horizon, :, None
                ],
                position_weights=jnp.asarray(self.position_weights),
                angle_weight=jnp.asarray(self.angle_weight),
                velocity_weights=jnp.asarray(self.velocity_weights),
                acceleration_weights=jnp.asarray(self.acceleration_weights),
                tolerance=jnp.asarray(self.tolerance),
                time_step_size=jnp.asarray(self.time_step_size),
            )
        )


@jax.jit
@jaxtyped
def pose_tracking_cost(
    *,
    poses: Float[JaxArray, "T 3 M"],
    velocities: Float[JaxArray, "T 3 M"],
    reference_poses: Float[JaxArray, "T 3 1"],
    reference_velocities: Float[JaxArray, "T 3 1"],
    reference_accelerations: Float[JaxArray, "T 3 1"],
    position_weights: Float[JaxArray, "2"],
    angle_weight: Scalar,
    velocity_weights: Float[JaxArray, "3"],
    acceleration_weights: Float[JaxArray, "3"],
    tolerance: Scalar,
    time_step_size: Scalar,
) -> Float[JaxArray, "T M"]:
    return (
        position_cost(
            poses,
            reference_poses,
            weights=position_weights,
            tolerance=tolerance,
        )
        + angle_weight * 2.0 * (1.0 - jnp.cos(poses[:, 2] - reference_poses[:, 2]))
        + weighted_squares(velocities - reference_velocities, weights=velocity_weights)
        + acceleration_cost(
            velocities,
            reference_accelerations,
            weights=acceleration_weights,
            time_step_size=time_step_size,
        )
    )


def position_cost(
    poses: Float[JaxArray, "T 3 M"],
    reference: Float[JaxArray, "T 3 1"],
    *,
    weights: Float[JaxArray, "2"],
    tolerance: Scalar,
) -> Float[JaxArray, "T M"]:
    error_x = poses[:, 0] - reference[:, 0]
    error_y = poses[:, 1] - reference[:, 1]
    cos, sin = jnp.cos(reference[:, 2]), jnp.sin(reference[:, 2])
    along = cos * error_x + sin * error_y
    across = -sin * error_x + cos * error_y

    return (weights[0] * along**2 + weights[1] * across**2) * share_beyond_tolerance(
        jnp.hypot(error_x, error_y), tolerance=tolerance
    )


def share_beyond_tolerance(
    distance: Float[JaxArray, "T M"], *, tolerance: Scalar
) -> Float[JaxArray, "T M"]:
    beyond = jnp.maximum(distance - tolerance, 0.0)
    safe_distance = jnp.where(distance > 0.0, distance, 1.0)

    return (beyond / safe_distance) ** 2


def acceleration_cost(
    velocities: Float[JaxArray, "T 3 M"],
    reference: Float[JaxArray, "T 3 1"],
    *,
    weights: Float[JaxArray, "3"],
    time_step_size: Scalar,
) -> Float[JaxArray, "T M"]:
    accelerations = jnp.diff(velocities, axis=0) / time_step_size
    costs = weighted_squares(accelerations - reference[1:], weights=weights)

    return jnp.concatenate([jnp.zeros((1, velocities.shape[2])), costs], axis=0)


def weighted_squares(
    errors: Float[JaxArray, "T 3 M"], *, weights: Float[JaxArray, "3"]
) -> Float[JaxArray, "T M"]:
    return jnp.einsum("i,tim->tm", weights, errors**2)
