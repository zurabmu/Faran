from typing import Any
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    DataType,
    StateBatch,
    ControlInputBatch,
    CostFunction,
    ContouringCost,
    LagCost,
    Error,
    Preference,
    Trajectory,
    TrajectoryPreferenceProvider,
    JaxControlInputBatch,
    JaxCosts,
    JaxPathParameters,
    JaxReferencePoints,
    JaxPositions,
    JaxPositionExtractor,
    JaxPathParameterExtractor,
    JaxPathVelocityExtractor,
)
from faran.states import JaxSimpleCosts

from jaxtyping import Array as JaxArray, Float, Scalar

import numpy as np
import jax
import jax.numpy as jnp


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxError(Error):
    """Contouring or lag error between the state batch and reference trajectory."""

    array: Float[JaxArray, "T M"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T M"]:
        return np.asarray(self.array)


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxPreference(Preference):
    """Preference score for each trajectory in the batch."""

    _array: Float[JaxArray, " M"]

    @staticmethod
    def create(array: Float[Array, " M"] | Float[JaxArray, " M"]) -> "JaxPreference":
        """Creates a JaxPreference from a NumPy array or a JAX array."""
        return JaxPreference(jnp.asarray(array))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, " M"]:
        return np.asarray(self.array)

    @property
    def rollout_count(self) -> int:
        return self.array.shape[0]

    @property
    def array(self) -> Float[JaxArray, " M"]:
        return self._array


@dataclass(kw_only=True, frozen=True)
class JaxContouringCost[StateBatchT](
    ContouringCost[ControlInputBatch, StateBatchT, JaxError],
    CostFunction[ControlInputBatch, StateBatchT, JaxCosts],
):
    """Penalizes lateral deviation from a reference trajectory."""

    reference: Trajectory[JaxPathParameters, JaxReferencePoints]
    path_parameter_extractor: JaxPathParameterExtractor[StateBatchT]
    position_extractor: JaxPositionExtractor[StateBatchT]
    weight: float

    @staticmethod
    def create[S](
        *,
        reference: Trajectory[JaxPathParameters, JaxReferencePoints],
        path_parameter_extractor: JaxPathParameterExtractor[S],
        position_extractor: JaxPositionExtractor[S],
        weight: float,
    ) -> "JaxContouringCost[S]":
        """Creates a contouring cost implemented with JAX.

        Args:
            reference: The reference trajectory to follow.
            path_parameter_extractor: Extracts the path parameters from a state batch.
            position_extractor: Extracts the (x, y) positions from a state batch.
            weight: The weight of the contouring cost.
        """
        return JaxContouringCost(
            reference=reference,
            path_parameter_extractor=path_parameter_extractor,
            position_extractor=position_extractor,
            weight=weight,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> JaxCosts:
        ref_points = self.reference.query(self.path_parameter_extractor(states))
        heading = ref_points.heading_array
        positions = self.position_extractor(states)

        return JaxSimpleCosts(
            contour_cost(
                heading=heading,
                x=positions.x_array,
                y=positions.y_array,
                x_ref=ref_points.x_array,
                y_ref=ref_points.y_array,
                weight=self.weight,
            )
        )

    def error(self, *, states: StateBatchT) -> JaxError:
        ref_points = self.reference.query(self.path_parameter_extractor(states))
        heading = ref_points.heading_array
        positions = self.position_extractor(states)

        return JaxError(
            contour_error(
                heading=heading,
                x=positions.x_array,
                y=positions.y_array,
                x_ref=ref_points.x_array,
                y_ref=ref_points.y_array,
            )
        )


@dataclass(kw_only=True, frozen=True)
class JaxLagCost[StateBatchT](
    LagCost[ControlInputBatch, StateBatchT, JaxError],
    CostFunction[ControlInputBatch, StateBatchT, JaxCosts],
):
    """Penalizes longitudinal deviation from a reference trajectory."""

    reference: Trajectory[JaxPathParameters, JaxReferencePoints]
    path_parameter_extractor: JaxPathParameterExtractor[StateBatchT]
    position_extractor: JaxPositionExtractor[StateBatchT]
    weight: float

    @staticmethod
    def create[S](
        *,
        reference: Trajectory[JaxPathParameters, JaxReferencePoints],
        path_parameter_extractor: JaxPathParameterExtractor[S],
        position_extractor: JaxPositionExtractor[S],
        weight: float,
    ) -> "JaxLagCost[S]":
        """Creates a lag cost implemented with JAX.

        Args:
            reference: The reference trajectory to follow.
            path_parameter_extractor: Extracts the path parameters from a state batch.
            position_extractor: Extracts the (x, y) positions from a state batch.
            weight: The weight of the lag cost.
        """
        return JaxLagCost(
            reference=reference,
            path_parameter_extractor=path_parameter_extractor,
            position_extractor=position_extractor,
            weight=weight,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> JaxCosts:
        ref_points, positions = self._reference_points_and_positions(states=states)
        heading = ref_points.heading_array

        return JaxSimpleCosts(
            lag_cost(
                heading=heading,
                x=positions.x_array,
                y=positions.y_array,
                x_ref=ref_points.x_array,
                y_ref=ref_points.y_array,
                weight=self.weight,
            )
        )

    def error(self, *, states: StateBatchT) -> JaxError:
        ref_points, positions = self._reference_points_and_positions(states=states)
        heading = ref_points.heading_array

        return JaxError(
            lag_error(
                heading=heading,
                x=positions.x_array,
                y=positions.y_array,
                x_ref=ref_points.x_array,
                y_ref=ref_points.y_array,
            )
        )

    def _reference_points_and_positions(
        self, *, states: StateBatchT
    ) -> tuple[JaxReferencePoints, JaxPositions]:
        return (
            self.reference.query(self.path_parameter_extractor(states)),
            self.position_extractor(states),
        )


@dataclass(kw_only=True, frozen=True)
class JaxProgressCost[InputBatchT](CostFunction[InputBatchT, StateBatch, JaxCosts]):
    """Rewards forward progress along a reference trajectory."""

    path_velocity_extractor: JaxPathVelocityExtractor[InputBatchT]
    time_step_size: float
    weight: float

    @staticmethod
    def create[I](
        *,
        path_velocity_extractor: JaxPathVelocityExtractor[I],
        time_step_size: float,
        weight: float,
    ) -> "JaxProgressCost[I]":
        """Creates a progress cost implemented with JAX.

        Args:
            path_velocity_extractor: Extracts path velocities from a control input batch.
            time_step_size: The time step size used in the trajectory simulation.
            weight: The weight of the progress cost.
        """
        return JaxProgressCost(
            path_velocity_extractor=path_velocity_extractor,
            time_step_size=time_step_size,
            weight=weight,
        )

    def __call__(self, *, inputs: InputBatchT, states: StateBatch) -> JaxCosts:
        path_velocities = self.path_velocity_extractor(inputs)

        return JaxSimpleCosts(
            progress_cost(
                path_velocities=path_velocities,
                time_step_size=self.time_step_size,
                weight=self.weight,
            )
        )


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class JaxControlSmoothingCost(CostFunction[JaxControlInputBatch, StateBatch, JaxCosts]):
    """Penalizes abrupt changes in control inputs between consecutive time steps."""

    weights: Float[JaxArray, " D_u"]

    @staticmethod
    def create(
        *, weights: Float[Array, " D_u"] | Float[JaxArray, " D_u"]
    ) -> "JaxControlSmoothingCost":
        """Creates a control smoothing cost implemented with JAX.

        Args:
            weights: The weights for each control input dimension.
        """
        return JaxControlSmoothingCost(weights=jnp.asarray(weights))

    def __call__(self, *, inputs: JaxControlInputBatch, states: StateBatch) -> JaxCosts:
        return JaxSimpleCosts(
            control_smoothing_cost(inputs=inputs.array, weights=self.weights)
        )


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class JaxControlEffortCost(CostFunction[JaxControlInputBatch, Any, JaxCosts]):
    """Penalizes large control input magnitudes."""

    weights: Float[JaxArray, " D_u"]

    @staticmethod
    def create(
        *,
        weights: Float[JaxArray, " D_u"] | Float[Array, " D_u"],
    ) -> "JaxControlEffortCost":
        """Creates a control effort cost implemented with JAX.

        Args:
            weights: The weights for each control input dimension.
        """
        return JaxControlEffortCost(weights=jnp.asarray(weights))

    def __call__(self, *, inputs: JaxControlInputBatch, states: Any) -> JaxCosts:
        return JaxSimpleCosts(
            control_effort_cost(inputs=inputs.array, weights=self.weights)
        )


@dataclass(kw_only=True, frozen=True)
class JaxGoalCost[StateBatchT](CostFunction[ControlInputBatch, StateBatchT, JaxCosts]):
    """Penalizes the squared distance of each position to a goal position."""

    goal: tuple[float, float]
    position_extractor: JaxPositionExtractor[StateBatchT]
    weight: float
    terminal_weight: float

    @staticmethod
    def create[S](
        *,
        goal: tuple[float, float],
        position_extractor: JaxPositionExtractor[S],
        weight: float,
        terminal_weight: float,
    ) -> "JaxGoalCost[S]":
        """Creates a goal cost implemented with JAX.

        Args:
            goal: The (x, y) position to reach.
            terminal_weight: Added to `weight` at the last time step of the horizon.
        """
        return JaxGoalCost(
            goal=goal,
            position_extractor=position_extractor,
            weight=weight,
            terminal_weight=terminal_weight,
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> JaxCosts:
        positions = self.position_extractor(states)
        goal_x, goal_y = self.goal

        return JaxSimpleCosts(
            goal_cost(
                x=positions.x_array,
                y=positions.y_array,
                goal_x=goal_x,
                goal_y=goal_y,
                weight=self.weight,
                terminal_weight=self.terminal_weight,
            )
        )


@dataclass(kw_only=True, frozen=True)
class JaxPreferenceCost[StateBatchT: StateBatch](
    CostFunction[ControlInputBatch, StateBatchT, JaxCosts]
):
    preference: TrajectoryPreferenceProvider[StateBatchT, JaxPreference]
    weight: Scalar

    @staticmethod
    def create[S: StateBatch](
        *,
        preference: TrajectoryPreferenceProvider[S, JaxPreference],
        weight: float,
    ) -> "JaxPreferenceCost[S]":
        """Creates a preference cost implemented with JAX.

        Args:
            preference: Provides a preference score for each state sequence in the batch, where higher
                scores indicate more preferred trajectories.
            weight: The weight of the preference cost.
        """
        return JaxPreferenceCost(preference=preference, weight=jnp.asarray(weight))

    def __call__(self, *, inputs: ControlInputBatch, states: StateBatchT) -> JaxCosts:
        preferences = self.preference(states)
        return JaxSimpleCosts(
            preference_cost(
                preferences=preferences.array,
                weight=self.weight,
                horizon=states.horizon,
                rollout_count=preferences.rollout_count,
            )
        )


@jax.jit
@jaxtyped
def contour_error(
    *,
    heading: Float[JaxArray, "T M"],
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    x_ref: Float[JaxArray, "T M"],
    y_ref: Float[JaxArray, "T M"],
) -> Float[JaxArray, "T M"]:
    return jnp.sin(heading) * (x - x_ref) - jnp.cos(heading) * (y - y_ref)


@jax.jit
@jaxtyped
def contour_cost(
    *,
    heading: Float[JaxArray, "T M"],
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    x_ref: Float[JaxArray, "T M"],
    y_ref: Float[JaxArray, "T M"],
    weight: Scalar,
) -> Float[JaxArray, "T M"]:
    error = contour_error(heading=heading, x=x, y=y, x_ref=x_ref, y_ref=y_ref)
    return weight * error**2


@jax.jit
@jaxtyped
def lag_error(
    *,
    heading: Float[JaxArray, "T M"],
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    x_ref: Float[JaxArray, "T M"],
    y_ref: Float[JaxArray, "T M"],
) -> Float[JaxArray, "T M"]:
    return -jnp.cos(heading) * (x - x_ref) - jnp.sin(heading) * (y - y_ref)


@jax.jit
@jaxtyped
def lag_cost(
    *,
    heading: Float[JaxArray, "T M"],
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    x_ref: Float[JaxArray, "T M"],
    y_ref: Float[JaxArray, "T M"],
    weight: Scalar,
) -> Float[JaxArray, "T M"]:
    error = lag_error(heading=heading, x=x, y=y, x_ref=x_ref, y_ref=y_ref)
    return weight * error**2


@jax.jit
@jaxtyped
def progress_cost(
    *, path_velocities: Float[JaxArray, "T M"], time_step_size: Scalar, weight: Scalar
) -> Float[JaxArray, "T M"]:
    return -weight * path_velocities * time_step_size


@jax.jit
@jaxtyped
def control_smoothing_cost(
    *, inputs: Float[JaxArray, "T D_u M"], weights: Float[JaxArray, " D_u"]
) -> Float[JaxArray, "T M"]:
    diffs = jnp.diff(inputs, axis=0, prepend=inputs[0:1, :, :])
    squared_diffs = diffs**2
    weighted_squared_diffs = squared_diffs * weights[jnp.newaxis, :, jnp.newaxis]
    cost_per_time_step = jnp.sum(weighted_squared_diffs, axis=1)
    return cost_per_time_step


@jax.jit
@jaxtyped
def control_effort_cost(
    *, inputs: Float[JaxArray, "T D_u M"], weights: Float[JaxArray, " D_u"]
) -> Float[JaxArray, "T M"]:
    return jnp.einsum("u,tum->tm", weights, inputs**2)


@jax.jit(static_argnames=["horizon", "rollout_count"])
@jaxtyped
def preference_cost(
    *,
    preferences: Float[JaxArray, " M"],
    weight: Scalar,
    horizon: int,
    rollout_count: int,
) -> Float[JaxArray, "T M"]:
    cost_per_timestep = -weight * preferences / horizon

    return jnp.broadcast_to(cost_per_timestep[jnp.newaxis, :], (horizon, rollout_count))


@jax.jit
@jaxtyped
def goal_cost(
    *,
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    goal_x: Scalar,
    goal_y: Scalar,
    weight: Scalar,
    terminal_weight: Scalar,
) -> Float[JaxArray, "T M"]:
    squared_distances = (x - goal_x) ** 2 + (y - goal_y) ** 2
    weights = jnp.full(x.shape[0], weight).at[-1].add(terminal_weight)

    return weights[:, jnp.newaxis] * squared_distances
