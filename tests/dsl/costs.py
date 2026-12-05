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
        array: 'Float[JaxArray, "T 3 M"]'

        @property
        def x_array(self) -> 'Float[JaxArray, "T M"]':
            return self.array[:, 0]

        @property
        def y_array(self) -> 'Float[JaxArray, "T M"]':
            return self.array[:, 1]

        @property
        def angle_array(self) -> 'Float[JaxArray, "T M"]':
            return self.array[:, 2]

        @property
        def horizon(self) -> int:
            return self.array.shape[0]

    @pytree
    @dataclass(frozen=True)
    class JaxFrameVelocities:
        array: 'Float[JaxArray, "T 3 M"]'

        @property
        def x_array(self) -> 'Float[JaxArray, "T M"]':
            return self.array[:, 0]

        @property
        def y_array(self) -> 'Float[JaxArray, "T M"]':
            return self.array[:, 1]

        @property
        def angular_array(self) -> 'Float[JaxArray, "T M"]':
            return self.array[:, 2]

        @property
        def horizon(self) -> int:
            return self.array.shape[0]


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
    array: Float[Array, "T 3 M"]

    def x(self) -> Float[Array, "T M"]:
        return self.array[:, 0]

    def y(self) -> Float[Array, "T M"]:
        return self.array[:, 1]

    def angle(self) -> Float[Array, "T M"]:
        return self.array[:, 2]

    @property
    def horizon(self) -> int:
        return self.array.shape[0]


@dataclass(frozen=True)
class NumPyFrameVelocities:
    array: Float[Array, "T 3 M"]

    def x(self) -> Float[Array, "T M"]:
        return self.array[:, 0]

    def y(self) -> Float[Array, "T M"]:
        return self.array[:, 1]

    def angular(self) -> Float[Array, "T M"]:
        return self.array[:, 2]

    @property
    def horizon(self) -> int:
        return self.array.shape[0]


class NumPyStateFrame:
    def poses(self, states: NumPyStateBatch, /) -> NumPyFramePoses:
        return NumPyFramePoses(np.asarray(states)[:, :3])

    def velocities(self, states: NumPyStateBatch, /) -> NumPyFrameVelocities:
        return NumPyFrameVelocities(np.asarray(states)[:, 3:6])


class JaxStateFrame:
    def poses(self, states: JaxStateBatch, /) -> "JaxFramePoses":
        return JaxFramePoses(states.array[:, :3])

    def velocities(self, states: JaxStateBatch, /) -> "JaxFrameVelocities":
        return JaxFrameVelocities(states.array[:, 3:6])


class numpy:
    @staticmethod
    def frame_of_states() -> NumPyStateFrame:
        """Extractor that reads a planar frame from states laid out as
        [x, y, angle, velocity x, velocity y, angular velocity]."""
        return NumPyStateFrame()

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
    def frame_of_states() -> JaxStateFrame:
        """Extractor that reads a planar frame from states laid out as
        [x, y, angle, velocity x, velocity y, angular velocity]."""
        return JaxStateFrame()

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
