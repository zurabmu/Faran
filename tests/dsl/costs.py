from dataclasses import dataclass

from faran import types

from jaxtyping import Float
from numtypes import Array, shape_of

import numpy as np
from needy import needs
from tests.dsl.optional import probe

with needs.modules(probe.jax):
    from faran import pytree
    from jaxtyping import Array as JaxArray
    import jax.numpy as jnp

    @pytree
    @dataclass(frozen=True)
    class JaxFramePoses:
        x_array: 'Float[JaxArray, "T M"]'
        y_array: 'Float[JaxArray, "T M"]'
        angle_array: 'Float[JaxArray, "T M"]'

        @property
        def horizon(self) -> int:
            return self.x_array.shape[0]

    @pytree
    @dataclass(frozen=True)
    class JaxFrameVelocities:
        x_array: 'Float[JaxArray, "T M"]'
        y_array: 'Float[JaxArray, "T M"]'
        angular_array: 'Float[JaxArray, "T M"]'

        @property
        def horizon(self) -> int:
            return self.x_array.shape[0]


type NumPyControlInputBatch = types.numpy.ControlInputBatch
type NumPyStateBatch = types.numpy.StateBatch
type NumPyCosts = types.numpy.Costs
type NumPyCostFunction = types.numpy.CostFunction

type JaxControlInputBatch = types.jax.ControlInputBatch
type JaxStateBatch = types.jax.StateBatch
type JaxCosts = types.jax.Costs
type JaxCostFunction = types.jax.CostFunction


@dataclass(frozen=True)
class NumPyFramePoses:
    x_array: Float[Array, "T M"]
    y_array: Float[Array, "T M"]
    angle_array: Float[Array, "T M"]

    def x(self) -> Float[Array, "T M"]:
        return self.x_array

    def y(self) -> Float[Array, "T M"]:
        return self.y_array

    def angle(self) -> Float[Array, "T M"]:
        return self.angle_array

    @property
    def horizon(self) -> int:
        return self.x_array.shape[0]


@dataclass(frozen=True)
class NumPyFrameVelocities:
    x_array: Float[Array, "T M"]
    y_array: Float[Array, "T M"]
    angular_array: Float[Array, "T M"]

    def x(self) -> Float[Array, "T M"]:
        return self.x_array

    def y(self) -> Float[Array, "T M"]:
        return self.y_array

    def angular(self) -> Float[Array, "T M"]:
        return self.angular_array

    @property
    def horizon(self) -> int:
        return self.x_array.shape[0]


class numpy:
    @staticmethod
    def frame_poses(
        *,
        x: Float[Array, "T M"],
        y: Float[Array, "T M"],
        angle: Float[Array, "T M"],
    ) -> NumPyFramePoses:
        return NumPyFramePoses(x_array=x, y_array=y, angle_array=angle)

    @staticmethod
    def frame_velocities(
        *,
        x: Float[Array, "T M"],
        y: Float[Array, "T M"],
        angular: Float[Array, "T M"],
    ) -> NumPyFrameVelocities:
        return NumPyFrameVelocities(x_array=x, y_array=y, angular_array=angular)

    @staticmethod
    def energy() -> NumPyCostFunction:
        """Cost function that penalizes control energy: cost = sum(u^2)."""

        def energy_cost(
            inputs: NumPyControlInputBatch, states: NumPyStateBatch
        ) -> NumPyCosts:
            T, M = inputs.horizon, inputs.rollout_count

            costs = np.sum(np.asarray(inputs) ** 2, axis=1)

            assert shape_of(costs, matches=(T, M), name="energy costs")

            return types.numpy.simple.costs(costs)

        return energy_cost

    @staticmethod
    def quadratic_distance_to_origin() -> NumPyCostFunction:
        """Cost function that penalizes distance from origin: cost = ||x||^2."""

        def quadratic_cost(
            inputs: NumPyControlInputBatch, states: NumPyStateBatch
        ) -> NumPyCosts:
            states_array = np.asarray(states)
            return types.numpy.simple.costs(np.sum(states_array**2, axis=1))

        return quadratic_cost


class jax:
    @staticmethod
    def frame_poses(
        *,
        x: Float[Array, "T M"],
        y: Float[Array, "T M"],
        angle: Float[Array, "T M"],
    ) -> "JaxFramePoses":
        return JaxFramePoses(
            x_array=jnp.asarray(x),
            y_array=jnp.asarray(y),
            angle_array=jnp.asarray(angle),
        )

    @staticmethod
    def frame_velocities(
        *,
        x: Float[Array, "T M"],
        y: Float[Array, "T M"],
        angular: Float[Array, "T M"],
    ) -> "JaxFrameVelocities":
        return JaxFrameVelocities(
            x_array=jnp.asarray(x),
            y_array=jnp.asarray(y),
            angular_array=jnp.asarray(angular),
        )

    @staticmethod
    def energy() -> JaxCostFunction:
        """Cost function that penalizes control energy: cost = sum(u^2)."""

        def energy_cost(
            inputs: JaxControlInputBatch, states: JaxStateBatch
        ) -> JaxCosts:
            return types.jax.simple.costs(jnp.sum(inputs.array**2, axis=1))

        return energy_cost

    @staticmethod
    def quadratic_distance_to_origin() -> JaxCostFunction:
        """Cost function that penalizes distance from origin: cost = ||x||^2."""

        def quadratic_cost(
            inputs: JaxControlInputBatch, states: JaxStateBatch
        ) -> JaxCosts:
            return types.jax.simple.costs(jnp.sum(states.array**2, axis=1))

        return quadratic_cost
