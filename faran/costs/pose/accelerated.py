from typing import NamedTuple
from dataclasses import dataclass

from faran.types import (
    pytree,
    ControlInputBatch,
    CostFunction,
    JaxCosts,
    JaxPlanarFrameExtractor,
    JaxPlanarFramePoses,
    JaxPlanarFrameVelocities,
    JaxPlanarPoseCoordinates,
    JaxPlanarPoseReference,
    PlanarPoseCoordinateWeights,
    PoseReferenceProvider,
    PlanarPositionErrorWeights,
    ExternalPoseReference,
)
from faran.costs.pose.common import CoordinateWeights, PositionWeights
from faran.states import JaxSimpleCosts

from jaxtyping import Array as JaxArray, Float, Scalar

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class JaxExternalPlanarPoseReference(ExternalPoseReference[JaxPlanarPoseReference]):
    """Provides the pose reference that was passed last, to `create` or to `replace`.
    Inside a compiled planner step, the reference that was passed before the step is
    provided."""

    reference: pytree.Variable[JaxPlanarPoseReference]

    @staticmethod
    def create(reference: JaxPlanarPoseReference) -> "JaxExternalPlanarPoseReference":
        return JaxExternalPlanarPoseReference(pytree.variable(reference))

    def __call__(self) -> JaxPlanarPoseReference:
        return self.reference.get()

    def replace(self, reference: JaxPlanarPoseReference) -> None:
        self.reference.set(reference)


@dataclass(kw_only=True, frozen=True)
class JaxPlanarPoseTrackingCost[StateBatchT](
    CostFunction[ControlInputBatch, StateBatchT, JaxCosts]
):
    """Penalizes the deviation of a planar frame from a reference pose, velocity and
    acceleration."""

    reference: PoseReferenceProvider[JaxPlanarPoseReference]
    frame: JaxPlanarFrameExtractor[StateBatchT]
    time_step_size: float
    position_weights: PositionWeights
    angle_weight: float
    velocity_weights: CoordinateWeights
    acceleration_weights: CoordinateWeights
    tolerance: float

    @staticmethod
    def create[S](
        *,
        reference: PoseReferenceProvider[JaxPlanarPoseReference],
        frame: JaxPlanarFrameExtractor[S],
        time_step_size: float,
        position_weights: PlanarPositionErrorWeights = {},
        angle_weight: float = 0.0,
        velocity_weights: PlanarPoseCoordinateWeights = {},
        acceleration_weights: PlanarPoseCoordinateWeights = {},
        tolerance: float = 0.0,
    ) -> "JaxPlanarPoseTrackingCost[S]":
        """Creates a planar pose tracking cost implemented with JAX.

        Args:
            reference: Provides the reference for at least the planning horizon.
            frame: Extracts the tracked frame from the states.
            time_step_size: The duration of a time step, in seconds.
            position_weights: Weights of the squared position error.
            angle_weight: Weight of the angle error.
            velocity_weights: Weights of the squared velocity error.
            acceleration_weights: Weights of the squared acceleration error.
            tolerance: The distance from the reference position, in meters, within
                which the position error is not penalized. Outside the tolerance, only
                the part of the distance beyond the tolerance is penalized.
        """
        assert time_step_size > 0.0, (
            f"The time step size must be positive, found {time_step_size}."
        )
        assert tolerance >= 0.0, (
            f"The tolerance must not be negative, found {tolerance}."
        )

        return JaxPlanarPoseTrackingCost(
            reference=reference,
            frame=frame,
            time_step_size=time_step_size,
            position_weights=PositionWeights.of(position_weights),
            angle_weight=angle_weight,
            velocity_weights=CoordinateWeights.of(velocity_weights),
            acceleration_weights=CoordinateWeights.of(acceleration_weights),
            tolerance=tolerance,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> JaxCosts:
        poses = self.frame.poses(states)
        reference = self.reference()
        reference_horizon = reference.poses().array.shape[0]

        assert reference_horizon >= poses.horizon, (
            f"The pose reference must cover the planning horizon. Expected at least "
            f"{poses.horizon} time steps, found {reference_horizon}."
        )

        return JaxSimpleCosts(
            pose_tracking_cost(
                poses=poses,
                velocities=self.frame.velocities(states),
                reference=reference,
                weights=Weights(
                    position=self.position_weights,
                    angle=self.angle_weight,
                    velocity=self.velocity_weights,
                    acceleration=self.acceleration_weights,
                ),
                tolerance=self.tolerance,
                time_step_size=self.time_step_size,
            )
        )


class Weights(NamedTuple):
    position: PositionWeights
    angle: float
    velocity: CoordinateWeights
    acceleration: CoordinateWeights


@jax.jit
def pose_tracking_cost(
    *,
    poses: JaxPlanarFramePoses,
    velocities: JaxPlanarFrameVelocities,
    reference: JaxPlanarPoseReference,
    weights: Weights,
    tolerance: float,
    time_step_size: float,
) -> Float[JaxArray, "T M"]:
    horizon = poses.horizon

    return (
        position_cost(
            poses,
            within(reference.poses(), horizon=horizon),
            weights=weights.position,
            tolerance=tolerance,
        )
        + angle_cost(
            poses, within(reference.poses(), horizon=horizon), weight=weights.angle
        )
        + velocity_cost(
            velocities,
            within(reference.velocities(), horizon=horizon),
            weights=weights.velocity,
        )
        + acceleration_cost(
            velocities,
            within(reference.accelerations(), horizon=horizon),
            weights=weights.acceleration,
            time_step_size=time_step_size,
        )
    )


def within(
    coordinates: JaxPlanarPoseCoordinates, *, horizon: int
) -> JaxPlanarPoseCoordinates:
    return JaxPlanarPoseCoordinates.wrap(coordinates.array[:horizon])


def position_cost(
    poses: JaxPlanarFramePoses,
    reference: JaxPlanarPoseCoordinates,
    *,
    weights: PositionWeights,
    tolerance: Scalar | float,
) -> Float[JaxArray, "T M"]:
    error_x = poses.x_array - reference.x_array[:, None]
    error_y = poses.y_array - reference.y_array[:, None]
    angle = reference.angle_array[:, None]
    along = jnp.cos(angle) * error_x + jnp.sin(angle) * error_y
    across = -jnp.sin(angle) * error_x + jnp.cos(angle) * error_y

    return (
        weights.along * along**2 + weights.across * across**2
    ) * share_beyond_tolerance(jnp.hypot(error_x, error_y), tolerance=tolerance)


def share_beyond_tolerance(
    distance: Float[JaxArray, "T M"], *, tolerance: Scalar | float
) -> Float[JaxArray, "T M"]:
    beyond = jnp.maximum(distance - tolerance, 0.0)
    safe_distance = jnp.where(distance > 0.0, distance, 1.0)

    return (beyond / safe_distance) ** 2


def angle_cost(
    poses: JaxPlanarFramePoses,
    reference: JaxPlanarPoseCoordinates,
    *,
    weight: Scalar | float,
) -> Float[JaxArray, "T M"]:
    error = poses.angle_array - reference.angle_array[:, None]

    return weight * 2.0 * (1.0 - jnp.cos(error))


def velocity_cost(
    velocities: JaxPlanarFrameVelocities,
    reference: JaxPlanarPoseCoordinates,
    *,
    weights: CoordinateWeights,
) -> Float[JaxArray, "T M"]:
    return weighted_squares(
        x=velocities.x_array - reference.x_array[:, None],
        y=velocities.y_array - reference.y_array[:, None],
        angle=velocities.angular_array - reference.angle_array[:, None],
        weights=weights,
    )


def acceleration_cost(
    velocities: JaxPlanarFrameVelocities,
    reference: JaxPlanarPoseCoordinates,
    *,
    weights: CoordinateWeights,
    time_step_size: Scalar | float,
) -> Float[JaxArray, "T M"]:
    def change_of(velocity: Float[JaxArray, "T M"]) -> Float[JaxArray, "T-1 M"]:
        return jnp.diff(velocity, axis=0) / time_step_size

    costs = weighted_squares(
        x=change_of(velocities.x_array) - reference.x_array[1:, None],
        y=change_of(velocities.y_array) - reference.y_array[1:, None],
        angle=change_of(velocities.angular_array) - reference.angle_array[1:, None],
        weights=weights,
    )

    return jnp.concatenate([jnp.zeros((1, costs.shape[1])), costs], axis=0)


def weighted_squares(
    *,
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    angle: Float[JaxArray, "T M"],
    weights: CoordinateWeights,
) -> Float[JaxArray, "T M"]:
    return weights.x * x**2 + weights.y * y**2 + weights.angle * angle**2
