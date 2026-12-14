from typing import Final, NamedTuple
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyStateBatch,
    NumPyControlInputBatch,
    NumPyCosts,
    NumPyCostFunction,
    NumPyTransitionModel,
    NumPyStateBatchCreator,
    NumPyControlInputBatchCreator,
    NumPyIlqrDerivatives,
    NumPyIlqrDerivativeProvider,
)
from faran.ilqr.basic.problem import Problem, StatesAndInputs

from jaxtyping import Float, Int

import numpy as np

# NOTE: These relative step sizes are chosen so that the truncation error of the
# central differences and the rounding error of the differences of the function
# values are balanced, as Nocedal and Wright (2006, Section 8.1) show for the first
# derivatives.
FIRST_DERIVATIVE_STEP: Final = float(np.finfo(float).eps ** (1 / 3))
SECOND_DERIVATIVE_STEP: Final = float(np.finfo(float).eps ** (1 / 4))

CORNER_SIGNS: Final = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])


@dataclass(kw_only=True, frozen=True)
class NumPyCentralDifferences[
    StateBatchT: NumPyStateBatch,
    InputBatchT: NumPyControlInputBatch,
](NumPyIlqrDerivativeProvider):
    """Computes the derivatives of the transition function of a model and of a cost
    function with central differences. The step of each difference is relative to the
    magnitude of the state or the control input that is changed. The derivatives with
    respect to a control input that the model clips are zero."""

    model: NumPyTransitionModel[StateBatchT, InputBatchT]
    cost_function: NumPyCostFunction[InputBatchT, StateBatchT, NumPyCosts]
    to_states: NumPyStateBatchCreator[StateBatchT]
    to_inputs: NumPyControlInputBatchCreator[InputBatchT]

    @staticmethod
    def create[SB: NumPyStateBatch, IB: NumPyControlInputBatch](
        *,
        model: NumPyTransitionModel[SB, IB],
        cost_function: NumPyCostFunction[IB, SB, NumPyCosts],
        to_states: NumPyStateBatchCreator[SB],
        to_inputs: NumPyControlInputBatchCreator[IB],
    ) -> "NumPyCentralDifferences[SB, IB]":
        """Creates a provider of the derivatives of `model` and `cost_function`.

        Args:
            to_states: Creates the state batches that the model and the cost function
                take.
            to_inputs: Creates the control input batches that the model and the cost
                function take.
        """
        return NumPyCentralDifferences(
            model=model,
            cost_function=cost_function,
            to_states=to_states,
            to_inputs=to_inputs,
        )

    def __call__(
        self,
        *,
        initial_state: Float[Array, " D_x"],
        states: Float[Array, "T D_x"],
        inputs: Float[Array, "T D_u"],
    ) -> NumPyIlqrDerivatives:
        problem = Problem(
            transition=self.model.transition(horizon=inputs.shape[0]),
            cost_function=self.cost_function,
            to_states=self.to_states,
            to_inputs=self.to_inputs,
        )
        transition_states, transition_inputs = transition_jacobians(
            problem,
            previous_states=np.concatenate([initial_state[None], states[:-1]]),
            inputs=inputs,
        )
        cost = cost_derivatives(problem, states=states, inputs=inputs)

        return NumPyIlqrDerivatives(
            transition_states=transition_states,
            transition_inputs=transition_inputs,
            cost_states=cost.states,
            cost_inputs=cost.inputs,
            cost_states_states=cost.states_states,
            cost_inputs_inputs=cost.inputs_inputs,
        )


class CostDerivatives(NamedTuple):
    states: Float[Array, "T D_x"]
    inputs: Float[Array, "T D_u"]
    states_states: Float[Array, "T D_x D_x"]
    inputs_inputs: Float[Array, "T D_u D_u"]


@dataclass(frozen=True)
class Layout:
    horizon: int
    state_dimension: int
    input_dimension: int

    def vector(
        self, states: Float[Array, "T D_x"], inputs: Float[Array, "T D_u"]
    ) -> Float[Array, " N"]:
        return np.concatenate([states.ravel(), inputs.ravel()])

    def states_and_inputs(self, vectors: Float[Array, "M N"]) -> StatesAndInputs:
        state_count = self.horizon * self.state_dimension
        point_count = vectors.shape[0]

        return StatesAndInputs(
            states=vectors[:, :state_count]
            .reshape(point_count, self.horizon, self.state_dimension)
            .transpose(1, 2, 0),
            inputs=vectors[:, state_count:]
            .reshape(point_count, self.horizon, self.input_dimension)
            .transpose(1, 2, 0),
        )

    @property
    def state_indices(self) -> Int[Array, "T D_x"]:
        return np.arange(self.horizon * self.state_dimension).reshape(
            self.horizon, self.state_dimension
        )

    @property
    def input_indices(self) -> Int[Array, "T D_u"]:
        return self.horizon * self.state_dimension + np.arange(
            self.horizon * self.input_dimension
        ).reshape(self.horizon, self.input_dimension)


def transition_jacobians(
    problem: Problem,
    *,
    previous_states: Float[Array, "T D_x"],
    inputs: Float[Array, "T D_u"],
) -> tuple[Float[Array, "T D_x D_x"], Float[Array, "T D_x D_u"]]:
    state_dimension = previous_states.shape[1]
    jacobians = np.stack(
        [
            transition_jacobian(problem, state=state, input=input, time_step=time_step)
            for time_step, (state, input) in enumerate(
                zip(previous_states, inputs, strict=True)
            )
        ]
    )

    return jacobians[..., :state_dimension], jacobians[..., state_dimension:]


def transition_jacobian(
    problem: Problem,
    *,
    state: Float[Array, " D_x"],
    input: Float[Array, " D_u"],
    time_step: int,
) -> Float[Array, "D_x N"]:
    point = np.concatenate([state, input])
    steps = steps_at(point, relative_step=FIRST_DERIVATIVE_STEP)
    shifts = np.diag(steps)
    points = np.concatenate([point + shifts, point - shifts]).T
    state_dimension = state.shape[0]
    advanced = problem.advanced(
        points[:state_dimension], points[state_dimension:], time_step=time_step
    )
    count = point.shape[0]

    return (advanced[:, :count] - advanced[:, count:]) / (2.0 * steps)


def cost_derivatives(
    problem: Problem, *, states: Float[Array, "T D_x"], inputs: Float[Array, "T D_u"]
) -> CostDerivatives:
    layout = Layout(
        horizon=inputs.shape[0],
        state_dimension=states.shape[1],
        input_dimension=inputs.shape[1],
    )
    point = layout.vector(states, inputs)
    first_steps = steps_at(point, relative_step=FIRST_DERIVATIVE_STEP)
    second_steps = steps_at(point, relative_step=SECOND_DERIVATIVE_STEP)
    gradient_points = gradient_points_around(point, steps=first_steps)
    state_pairs = block_pairs(layout.state_indices)
    input_pairs = block_pairs(layout.input_indices)
    state_points = hessian_points_around(point, steps=second_steps, pairs=state_pairs)
    input_points = hessian_points_around(point, steps=second_steps, pairs=input_pairs)

    gradient_costs, state_costs, input_costs = np.split(
        total_costs(
            problem,
            layout,
            np.concatenate([gradient_points, state_points, input_points]),
        ),
        np.cumsum([len(gradient_points), len(state_points)]),
    )
    gradient = gradient_from(gradient_costs, steps=first_steps)

    return CostDerivatives(
        states=gradient[layout.state_indices],
        inputs=gradient[layout.input_indices],
        states_states=hessian_blocks_from(
            state_costs,
            steps=second_steps,
            pairs=state_pairs,
            dimension=layout.state_dimension,
        ),
        inputs_inputs=hessian_blocks_from(
            input_costs,
            steps=second_steps,
            pairs=input_pairs,
            dimension=layout.input_dimension,
        ),
    )


class Pairs(NamedTuple):
    first: Int[Array, " P"]
    second: Int[Array, " P"]
    rows: Int[Array, " B"]
    columns: Int[Array, " B"]


def block_pairs(indices: Int[Array, "T D"]) -> Pairs:
    rows, columns = np.triu_indices(indices.shape[1])

    return Pairs(
        first=indices[:, rows].ravel(),
        second=indices[:, columns].ravel(),
        rows=rows,
        columns=columns,
    )


def gradient_points_around(
    point: Float[Array, " N"], *, steps: Float[Array, " N"]
) -> Float[Array, "2N N"]:
    shifts = np.diag(steps)

    return np.concatenate([point + shifts, point - shifts])


def hessian_points_around(
    point: Float[Array, " N"], *, steps: Float[Array, " N"], pairs: Pairs
) -> Float[Array, "4P N"]:
    pair_count = pairs.first.shape[0]
    points = np.tile(point, (len(CORNER_SIGNS), pair_count, 1))
    indices = np.arange(pair_count)

    for corner, (first_sign, second_sign) in enumerate(CORNER_SIGNS):
        points[corner, indices, pairs.first] += first_sign * steps[pairs.first]
        points[corner, indices, pairs.second] += second_sign * steps[pairs.second]

    return points.reshape(-1, point.shape[0])


def gradient_from(
    costs: Float[Array, " 2N"], *, steps: Float[Array, " N"]
) -> Float[Array, " N"]:
    forward, backward = np.split(costs, 2)

    return (forward - backward) / (2.0 * steps)


def hessian_blocks_from(
    costs: Float[Array, " 4P"],
    *,
    steps: Float[Array, " N"],
    pairs: Pairs,
    dimension: int,
) -> Float[Array, "T D D"]:
    plus_plus, plus_minus, minus_plus, minus_minus = costs.reshape(
        len(CORNER_SIGNS), -1
    )
    values = (plus_plus - plus_minus - minus_plus + minus_minus) / (
        4.0 * steps[pairs.first] * steps[pairs.second]
    )
    entries = values.reshape(-1, pairs.rows.shape[0])
    blocks = np.zeros((entries.shape[0], dimension, dimension))
    blocks[:, pairs.rows, pairs.columns] = entries
    blocks[:, pairs.columns, pairs.rows] = entries

    return blocks


def total_costs(
    problem: Problem, layout: Layout, points: Float[Array, "M N"]
) -> Float[Array, " M"]:
    return problem.costs(layout.states_and_inputs(points)).sum(axis=0)


def steps_at(point: Float[Array, " N"], *, relative_step: float) -> Float[Array, " N"]:
    return relative_step * np.maximum(1.0, np.abs(point))
