from dataclasses import dataclass

from faran.types import (
    Array,
    ControlInputBatch,
    CostFunction,
    NumPyCosts,
    NumPyPlanarFrameExtractor,
    NumPyPlanarPoseReference,
    PoseReferenceProvider,
    StoredPoseReference,
)
from faran.states import NumPySimpleCosts

from jaxtyping import Float

import numpy as np


@dataclass
class NumPyStoredPoseReference(StoredPoseReference[NumPyPlanarPoseReference]):
    """Provides the reference stored last."""

    reference: NumPyPlanarPoseReference

    @staticmethod
    def create(reference: NumPyPlanarPoseReference) -> "NumPyStoredPoseReference":
        return NumPyStoredPoseReference(reference)

    def __call__(self) -> NumPyPlanarPoseReference:
        return self.reference

    def replace(self, reference: NumPyPlanarPoseReference) -> None:
        self.reference = reference


@dataclass(kw_only=True, frozen=True)
class NumPyPoseTrackingCost[StateBatchT](
    CostFunction[ControlInputBatch, StateBatchT, NumPyCosts]
):
    """Penalizes the deviation of a planar frame from a reference pose, velocity and
    acceleration."""

    reference: PoseReferenceProvider[NumPyPlanarPoseReference]
    frame: NumPyPlanarFrameExtractor[StateBatchT]
    time_step_size: float
    position_weights: tuple[float, float]
    angle_weight: float
    velocity_weights: tuple[float, float, float]
    acceleration_weights: tuple[float, float, float]
    tolerance: float

    @staticmethod
    def create[S](
        *,
        reference: PoseReferenceProvider[NumPyPlanarPoseReference],
        frame: NumPyPlanarFrameExtractor[S],
        time_step_size: float,
        position_weights: tuple[float, float] = (0.0, 0.0),
        angle_weight: float = 0.0,
        velocity_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
        acceleration_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
        tolerance: float = 0.0,
    ) -> "NumPyPoseTrackingCost[S]":
        """Creates a pose tracking cost implemented with NumPy.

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

        return NumPyPoseTrackingCost(
            reference=reference,
            frame=frame,
            time_step_size=time_step_size,
            position_weights=position_weights,
            angle_weight=angle_weight,
            velocity_weights=velocity_weights,
            acceleration_weights=acceleration_weights,
            tolerance=tolerance,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> NumPyCosts:
        poses = self.frame.poses(states)
        velocities = self.frame.velocities(states)
        reference = self.reference()
        horizon = poses.shape[0]
        reference_horizon = reference.poses().array.shape[0]

        assert reference_horizon >= horizon, (
            f"The pose reference must cover the planning horizon. Expected at least "
            f"{horizon} time steps, found {reference_horizon}."
        )

        reference_poses = reference.poses().array[:horizon, :, None]
        reference_velocities = reference.velocities().array[:horizon, :, None]
        reference_accelerations = reference.accelerations().array[:horizon, :, None]

        return NumPySimpleCosts(
            self._position_cost(poses, reference_poses)
            + self._angle_cost(poses, reference_poses)
            + weighted_squares(
                velocities - reference_velocities, weights=self.velocity_weights
            )
            + self._acceleration_cost(velocities, reference_accelerations)
        )

    def _position_cost(
        self, poses: Float[Array, "T 3 M"], reference: Float[Array, "T 3 1"]
    ) -> Float[Array, "T M"]:
        error_x = poses[:, 0] - reference[:, 0]
        error_y = poses[:, 1] - reference[:, 1]
        cos, sin = np.cos(reference[:, 2]), np.sin(reference[:, 2])
        along = cos * error_x + sin * error_y
        across = -sin * error_x + cos * error_y
        along_weight, across_weight = self.position_weights

        return (along_weight * along**2 + across_weight * across**2) * (
            self._share_beyond_tolerance(np.hypot(error_x, error_y))
        )

    def _share_beyond_tolerance(
        self, distance: Float[Array, "T M"]
    ) -> Float[Array, "T M"]:
        beyond = np.maximum(distance - self.tolerance, 0.0)
        safe_distance = np.where(distance > 0.0, distance, 1.0)

        return (beyond / safe_distance) ** 2

    def _angle_cost(
        self, poses: Float[Array, "T 3 M"], reference: Float[Array, "T 3 1"]
    ) -> Float[Array, "T M"]:
        return self.angle_weight * 2.0 * (1.0 - np.cos(poses[:, 2] - reference[:, 2]))

    def _acceleration_cost(
        self, velocities: Float[Array, "T 3 M"], reference: Float[Array, "T 3 1"]
    ) -> Float[Array, "T M"]:
        accelerations = np.diff(velocities, axis=0) / self.time_step_size
        costs = weighted_squares(
            accelerations - reference[1:], weights=self.acceleration_weights
        )

        return np.concatenate([np.zeros((1, velocities.shape[2])), costs], axis=0)


def weighted_squares(
    errors: Float[Array, "T 3 M"], *, weights: tuple[float, float, float]
) -> Float[Array, "T M"]:
    return np.einsum("i,tim->tm", np.array(weights), errors**2)
