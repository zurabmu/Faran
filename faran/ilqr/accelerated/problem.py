from typing import Callable, NamedTuple
from dataclasses import dataclass

from faran.types import (
    JaxStateBatch,
    JaxControlInputBatch,
    JaxCosts,
    JaxCostFunction,
    JaxTransition,
    JaxStateBatchCreator,
    JaxControlInputBatchCreator,
)

from jaxtyping import Array as JaxArray, Float, Int, Scalar

import jax
import jax.numpy as jnp

type Control = Callable[
    [Float[JaxArray, "D_x M"], Int[JaxArray, ""]], Float[JaxArray, "D_u M"]
]


class Trajectory(NamedTuple):
    states: Float[JaxArray, "T+1 D_x"]
    inputs: Float[JaxArray, "T D_u"]
    costs: Float[JaxArray, " T"]

    @property
    def cost(self) -> Scalar:
        return self.costs.sum()


class StatesAndInputs(NamedTuple):
    states: Float[JaxArray, "T D_x M"]
    inputs: Float[JaxArray, "T D_u M"]


@dataclass(kw_only=True, frozen=True)
class Problem[StateBatchT: JaxStateBatch, InputBatchT: JaxControlInputBatch]:
    transition: JaxTransition[StateBatchT, InputBatchT]
    cost_function: JaxCostFunction[InputBatchT, StateBatchT, JaxCosts]
    to_states: JaxStateBatchCreator[StateBatchT]
    to_inputs: JaxControlInputBatchCreator[InputBatchT]

    def trajectory(
        self, initial_state: Float[JaxArray, " D_x"], inputs: Float[JaxArray, "T D_u"]
    ) -> Trajectory:
        simulated = self.simulated(
            initial_state,
            control=lambda states, time_step: inputs[time_step][:, None],
            horizon=inputs.shape[0],
            trajectory_count=1,
        )

        return Trajectory(
            states=jnp.concatenate([initial_state[None], simulated.states[..., 0]]),
            inputs=inputs,
            costs=self.costs(simulated)[:, 0],
        )

    def simulated(
        self,
        initial_state: Float[JaxArray, " D_x"],
        *,
        control: Control,
        horizon: int,
        trajectory_count: int,
    ) -> StatesAndInputs:
        def time_step(
            states: Float[JaxArray, "D_x M"], time_step: Int[JaxArray, ""]
        ) -> tuple[Float[JaxArray, "D_x M"], StatesAndInputs]:
            inputs = control(states, time_step)
            next_states = self.advanced(states, inputs, time_step=time_step)

            return next_states, StatesAndInputs(states=next_states, inputs=inputs)

        _, simulated = jax.lax.scan(
            time_step,
            jnp.tile(initial_state[:, None], (1, trajectory_count)),
            jnp.arange(horizon),
        )

        return simulated

    def advanced(
        self,
        states: Float[JaxArray, "D_x M"],
        inputs: Float[JaxArray, "D_u M"],
        *,
        time_step: Int[JaxArray, ""],
    ) -> Float[JaxArray, "D_x M"]:
        return self.transition(
            inputs=self.to_inputs(array=inputs[None]),
            states=self.to_states(array=states[None]),
            time_step=time_step,
        ).array[0]

    def costs(self, states_and_inputs: StatesAndInputs) -> Float[JaxArray, "T M"]:
        return self.cost_function(
            inputs=self.to_inputs(array=states_and_inputs.inputs),
            states=self.to_states(array=states_and_inputs.states),
        ).array
