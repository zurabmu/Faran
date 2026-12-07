from typing import Callable
from dataclasses import dataclass

from faran import types
from faran.types import NumPyPlanarFramePoses, NumPyPlanarFrameVelocities

from numtypes import Array, shape_of
from jaxtyping import Bool

from tests.dsl.numeric import ArrayConvertible

import numpy as np
from needy import needs
from tests.dsl.optional import probe

with needs.modules(probe.jax):
    from faran.types import JaxPlanarFramePoses, JaxPlanarFrameVelocities

    import jax.numpy as jnp


type NumPyControlInputBatch = types.numpy.ControlInputBatch
type NumPyStateBatch = types.numpy.StateBatch
type NumPyCosts = types.numpy.Costs
type NumPyCostFunction = types.numpy.CostFunction

type JaxControlInputBatch = types.jax.ControlInputBatch
type JaxStateBatch = types.jax.StateBatch
type JaxCosts = types.jax.Costs
type JaxCostFunction = types.jax.CostFunction


def is_penalized(costs: ArrayConvertible) -> Bool[Array, "T M"]:
    return ~np.isclose(costs, 0.0)


@dataclass(frozen=True)
class Frame[StateBatchT, PosesT, VelocitiesT]:
    poses_of: Callable[[StateBatchT], PosesT]
    velocities_of: Callable[[StateBatchT], VelocitiesT]

    def poses(self, states: StateBatchT, /) -> PosesT:
        return self.poses_of(states)

    def velocities(self, states: StateBatchT, /) -> VelocitiesT:
        return self.velocities_of(states)


class numpy:
    @staticmethod
    def frame[StateBatchT](
        *,
        poses: Callable[[StateBatchT], NumPyPlanarFramePoses],
        velocities: Callable[[StateBatchT], NumPyPlanarFrameVelocities],
    ) -> Frame[StateBatchT, NumPyPlanarFramePoses, NumPyPlanarFrameVelocities]:
        return Frame(poses_of=poses, velocities_of=velocities)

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
    def frame[StateBatchT](
        *,
        poses: Callable[[StateBatchT], "JaxPlanarFramePoses"],
        velocities: Callable[[StateBatchT], "JaxPlanarFrameVelocities"],
    ) -> "Frame[StateBatchT, JaxPlanarFramePoses, JaxPlanarFrameVelocities]":
        return Frame(poses_of=poses, velocities_of=velocities)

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
