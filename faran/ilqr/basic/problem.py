from typing import Callable, NamedTuple
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyStateBatch,
    NumPyControlInputBatch,
    NumPyCosts,
    NumPyCostFunction,
    NumPyTransition,
    NumPyStateBatchCreator,
    NumPyControlInputBatchCreator,
)

from jaxtyping import Float

import numpy as np

type Control = Callable[[Float[Array, "D_x M"], int], Float[Array, "D_u M"]]


class Trajectory(NamedTuple):
    states: Float[Array, "T+1 D_x"]
    inputs: Float[Array, "T D_u"]
    costs: Float[Array, " T"]

    @property
    def cost(self) -> float:
        return float(self.costs.sum())


class StatesAndInputs(NamedTuple):
    states: Float[Array, "T D_x M"]
    inputs: Float[Array, "T D_u M"]


@dataclass(kw_only=True, frozen=True)
class Problem[StateBatchT: NumPyStateBatch, InputBatchT: NumPyControlInputBatch]:
    transition: NumPyTransition[StateBatchT, InputBatchT]
    cost_function: NumPyCostFunction[InputBatchT, StateBatchT, NumPyCosts]
    to_states: NumPyStateBatchCreator[StateBatchT]
    to_inputs: NumPyControlInputBatchCreator[InputBatchT]

    def trajectory(
        self, initial_state: Float[Array, " D_x"], inputs: Float[Array, "T D_u"]
    ) -> Trajectory:
        simulated = self.simulated(
            initial_state,
            control=lambda states, time_step: inputs[time_step][:, None],
            horizon=inputs.shape[0],
            trajectory_count=1,
        )

        return Trajectory(
            states=np.concatenate([initial_state[None], simulated.states[..., 0]]),
            inputs=inputs,
            costs=self.costs(simulated)[:, 0],
        )

    def simulated(
        self,
        initial_state: Float[Array, " D_x"],
        *,
        control: Control,
        horizon: int,
        trajectory_count: int,
    ) -> StatesAndInputs:
        states, inputs = [], []
        current = np.tile(initial_state[:, None], (1, trajectory_count))

        for time_step in range(horizon):
            step_inputs = control(current, time_step)
            current = self.advanced(current, step_inputs, time_step=time_step)
            states.append(current)
            inputs.append(step_inputs)

        return StatesAndInputs(states=np.stack(states), inputs=np.stack(inputs))

    def advanced(
        self,
        states: Float[Array, "D_x M"],
        inputs: Float[Array, "D_u M"],
        *,
        time_step: int,
    ) -> Float[Array, "D_x M"]:
        return self.transition(
            inputs=self.to_inputs(array=inputs[None]),
            states=self.to_states(array=states[None]),
            time_step=time_step,
        ).array[0]

    def costs(self, states_and_inputs: StatesAndInputs) -> Float[Array, "T M"]:
        return self.cost_function(
            inputs=self.to_inputs(array=states_and_inputs.inputs),
            states=self.to_states(array=states_and_inputs.states),
        ).array
