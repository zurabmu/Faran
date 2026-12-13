from dataclasses import dataclass

from faran.types import (
    NumPyTime,
    Array,
    ControlInputBatch,
    CostFunction,
    NumPyCosts,
    NumPyPlanarFrameExtractor,
    NumPyPlanarFramePoses,
    NumPyPlanarFrameVelocities,
    NumPyPlanarPoseCoordinates,
    NumPyPlanarPoseReference,
    PlanarPoseCoordinateWeights,
    PlanarPoseTrajectory,
    PoseReferenceProvider,
    PlanarPositionErrorWeights,
    ExternalPoseReference,
    FollowingPoseReference,
)
from faran.costs.pose.common import CoordinateWeights, PositionWeights
from faran.states import NumPySimpleCosts

from jaxtyping import Float

import numpy as np


@dataclass
class NumPyExternalPlanarPoseReference(ExternalPoseReference[NumPyPlanarPoseReference]):
    """Provides the pose reference that was passed last, to `create` or to `replace`."""

    reference: NumPyPlanarPoseReference

    @staticmethod
    def create(
        reference: NumPyPlanarPoseReference,
    ) -> "NumPyExternalPlanarPoseReference":
        return NumPyExternalPlanarPoseReference(reference)

    def __call__(self) -> NumPyPlanarPoseReference:
        return self.reference

    def replace(self, reference: NumPyPlanarPoseReference) -> None:
        self.reference = reference


@dataclass(kw_only=True)
class NumPyFollowingPlanarPoseReference(
    FollowingPoseReference[NumPyPlanarPoseReference]
):
    """Provides the pose reference of a trajectory at the end of each time step of a
    horizon. The horizon starts at the step passed last to `start_at`, or at step 0
    before the first call."""

    trajectory: PlanarPoseTrajectory[NumPyPlanarPoseReference]
    horizon: int
    time: NumPyTime
    reference: NumPyPlanarPoseReference

    @staticmethod
    def create(
        trajectory: PlanarPoseTrajectory[NumPyPlanarPoseReference],
        *,
        horizon: int,
        time: NumPyTime,
    ) -> "NumPyFollowingPlanarPoseReference":
        """Creates a reference that follows `trajectory`.

        Args:
            horizon: The number of time steps of the provided reference.
            time: The time configuration of the planner.
        """
        assert horizon > 0, f"The horizon must be positive, found {horizon}."

        return NumPyFollowingPlanarPoseReference(
            trajectory=trajectory,
            horizon=horizon,
            time=time,
            reference=reference_following(
                trajectory, start=0, horizon=horizon, time=time
            ),
        )

    def __call__(self) -> NumPyPlanarPoseReference:
        return self.reference

    def start_at(self, *, step: int) -> None:
        self.reference = reference_following(
            self.trajectory, start=step, horizon=self.horizon, time=self.time
        )


@dataclass(kw_only=True, frozen=True)
class NumPyPlanarPoseTrackingCost[StateBatchT](
    CostFunction[ControlInputBatch, StateBatchT, NumPyCosts]
):
    """Penalizes the deviation of a planar frame from a reference pose, velocity and
    acceleration."""

    reference: PoseReferenceProvider[NumPyPlanarPoseReference]
    frame: NumPyPlanarFrameExtractor[StateBatchT]
    time: NumPyTime
    position_weights: PositionWeights
    angle_weight: float
    velocity_weights: CoordinateWeights
    acceleration_weights: CoordinateWeights
    tolerance: float

    @staticmethod
    def create[S](
        *,
        reference: PoseReferenceProvider[NumPyPlanarPoseReference],
        frame: NumPyPlanarFrameExtractor[S],
        time: NumPyTime,
        position_weights: PlanarPositionErrorWeights = {},
        angle_weight: float = 0.0,
        velocity_weights: PlanarPoseCoordinateWeights = {},
        acceleration_weights: PlanarPoseCoordinateWeights = {},
        tolerance: float = 0.0,
    ) -> "NumPyPlanarPoseTrackingCost[S]":
        """Creates a planar pose tracking cost implemented with NumPy.

        Args:
            reference: Provides the reference for at least the planning horizon.
            frame: Extracts the tracked frame from the states.
            time: The time configuration of the states.
            position_weights: Weights of the squared position error.
            angle_weight: Weight of the angle error.
            velocity_weights: Weights of the squared velocity error.
            acceleration_weights: Weights of the squared acceleration error.
            tolerance: The distance from the reference position, in meters, within
                which the position error is not penalized. Outside the tolerance, only
                the part of the distance beyond the tolerance is penalized.
        """
        assert tolerance >= 0.0, (
            f"The tolerance must not be negative, found {tolerance}."
        )

        return NumPyPlanarPoseTrackingCost(
            reference=reference,
            frame=frame,
            time=time,
            position_weights=PositionWeights.of(position_weights),
            angle_weight=angle_weight,
            velocity_weights=CoordinateWeights.of(velocity_weights),
            acceleration_weights=CoordinateWeights.of(acceleration_weights),
            tolerance=tolerance,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> NumPyCosts:
        poses = self.frame.poses(states)
        velocities = self.frame.velocities(states)
        reference = self.reference()
        assert_covers(reference, horizon=poses.horizon)

        return NumPySimpleCosts(
            self._position_cost(poses, reference.poses())
            + self._angle_cost(poses, reference.poses())
            + self._velocity_cost(velocities, reference.velocities())
            + self._acceleration_cost(velocities, reference.accelerations())
        )

    def _position_cost(
        self, poses: NumPyPlanarFramePoses, reference: NumPyPlanarPoseCoordinates
    ) -> Float[Array, "T M"]:
        horizon = poses.horizon
        error_x = poses.x() - reference.x()[:horizon, None]
        error_y = poses.y() - reference.y()[:horizon, None]
        angle = reference.angle()[:horizon, None]
        along = np.cos(angle) * error_x + np.sin(angle) * error_y
        across = -np.sin(angle) * error_x + np.cos(angle) * error_y
        weights = self.position_weights

        return (weights.along * along**2 + weights.across * across**2) * (
            self._share_beyond_tolerance(np.hypot(error_x, error_y))
        )

    def _share_beyond_tolerance(
        self, distance: Float[Array, "T M"]
    ) -> Float[Array, "T M"]:
        beyond = np.maximum(distance - self.tolerance, 0.0)
        safe_distance = np.where(distance > 0.0, distance, 1.0)

        return (beyond / safe_distance) ** 2

    def _angle_cost(
        self, poses: NumPyPlanarFramePoses, reference: NumPyPlanarPoseCoordinates
    ) -> Float[Array, "T M"]:
        error = poses.angle() - reference.angle()[: poses.horizon, None]

        return self.angle_weight * 2.0 * (1.0 - np.cos(error))

    def _velocity_cost(
        self,
        velocities: NumPyPlanarFrameVelocities,
        reference: NumPyPlanarPoseCoordinates,
    ) -> Float[Array, "T M"]:
        horizon = velocities.horizon

        return weighted_squares(
            x=velocities.x() - reference.x()[:horizon, None],
            y=velocities.y() - reference.y()[:horizon, None],
            angle=velocities.angular() - reference.angle()[:horizon, None],
            weights=self.velocity_weights,
        )

    def _acceleration_cost(
        self,
        velocities: NumPyPlanarFrameVelocities,
        reference: NumPyPlanarPoseCoordinates,
    ) -> Float[Array, "T M"]:
        horizon = velocities.horizon
        costs = weighted_squares(
            x=self._change_of(velocities.x()) - reference.x()[1:horizon, None],
            y=self._change_of(velocities.y()) - reference.y()[1:horizon, None],
            angle=self._change_of(velocities.angular())
            - reference.angle()[1:horizon, None],
            weights=self.acceleration_weights,
        )

        return np.concatenate([np.zeros((1, costs.shape[1])), costs], axis=0)

    def _change_of(self, velocity: Float[Array, "T M"]) -> Float[Array, "T-1 M"]:
        return np.diff(velocity, axis=0) / self.time.step_size


def assert_covers(reference: NumPyPlanarPoseReference, *, horizon: int) -> None:
    reference_horizon = reference.poses().array.shape[0]

    assert reference_horizon >= horizon, (
        f"The pose reference must cover the planning horizon. Expected at least "
        f"{horizon} time steps, found {reference_horizon}."
    )


def weighted_squares(
    *,
    x: Float[Array, "T M"],
    y: Float[Array, "T M"],
    angle: Float[Array, "T M"],
    weights: CoordinateWeights,
) -> Float[Array, "T M"]:
    return weights.x * x**2 + weights.y * y**2 + weights.angle * angle**2


def reference_following(
    trajectory: PlanarPoseTrajectory[NumPyPlanarPoseReference],
    *,
    start: int,
    horizon: int,
    time: NumPyTime,
) -> NumPyPlanarPoseReference:
    return trajectory.query(time.at(start + np.arange(1, horizon + 1)))
