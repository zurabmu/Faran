from typing import cast
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyState,
    NumPyStateBatch,
    NumPyControlInputSequence,
    NumPyControlInputBatch,
    NumPyCosts,
    NumPyCostFunction,
    NumPyPaddingFunction,
    NumPyTransitionModel,
    NumPyStateBatchCreator,
    NumPyControlInputBatchCreator,
    Ilqr,
    IlqrControl,
    IlqrDebugData,
    NumPyIlqrDerivativeProvider,
    NumPyIlqrLineSearch,
    NumPyIlqrRegularization,
)
from faran.mppi import NumPyZeroPadding
from faran.ilqr.basic.differences import NumPyCentralDifferences
from faran.ilqr.basic.iteration import improved
from faran.ilqr.basic.parallel import NumPyParallelLineSearch
from faran.ilqr.basic.problem import Problem
from faran.ilqr.basic.regularization import NumPyAdaptiveRegularization

from jaxtyping import Float

import numpy as np


@dataclass(kw_only=True, frozen=True)
class NumPyIlqr[
    StateBatchT: NumPyStateBatch,
    InputSequenceT: NumPyControlInputSequence,
    InputBatchT: NumPyControlInputBatch,
    PaddingT: NumPyControlInputSequence = InputSequenceT,
](Ilqr[NumPyState, InputSequenceT, Float[Array, "I T"]]):
    """Plans control inputs with the iterative linear quadratic regulator (iLQR)."""

    model: NumPyTransitionModel[StateBatchT, InputBatchT]
    cost_function: NumPyCostFunction[InputBatchT, StateBatchT, NumPyCosts]
    to_states: NumPyStateBatchCreator[StateBatchT]
    to_inputs: NumPyControlInputBatchCreator[InputBatchT]
    planning_interval: int
    padding_function: NumPyPaddingFunction[InputSequenceT, PaddingT]
    iterations: int
    derivatives: NumPyIlqrDerivativeProvider
    regularization: NumPyIlqrRegularization
    line_search: NumPyIlqrLineSearch

    @staticmethod
    def create[
        SB: NumPyStateBatch,
        IS: NumPyControlInputSequence,
        IB: NumPyControlInputBatch,
        P: NumPyControlInputSequence = IS,
    ](
        *,
        model: NumPyTransitionModel[SB, IB],
        cost_function: NumPyCostFunction[IB, SB, NumPyCosts],
        to_states: NumPyStateBatchCreator[SB],
        to_inputs: NumPyControlInputBatchCreator[IB],
        planning_interval: int = 1,
        padding_function: NumPyPaddingFunction[IS, P] | None = None,
        iterations: int = 1,
        derivatives: NumPyIlqrDerivativeProvider | None = None,
        regularization: NumPyIlqrRegularization | None = None,
        line_search: NumPyIlqrLineSearch | None = None,
    ) -> "NumPyIlqr[SB, IS, IB, P]":
        """Creates an iLQR planner.

        Args:
            model: Simulates the trajectories with the transition function of the
                model.
            cost_function: Computes the cost of each time step.
            to_states: Creates the state batches that the model and the cost function
                take.
            to_inputs: Creates the control input batches that the model and the cost
                function take.
            planning_interval: The number of time steps by which the optimal sequence
                is shifted to give the nominal sequence of the next planner step. The
                interval must be positive.
            padding_function: Fills the time steps at the end of the shifted sequence.
                By default, the time steps are filled with zero control inputs.
            iterations: The number of iLQR iterations in each planner step. The number
                must be positive.
            derivatives: Computes the derivatives of the transition function and the
                cost. By default, the derivatives of `model` and `cost_function` are
                computed with `ilqr.derivatives.central_differences()`.
            regularization: The regularization that each planner step starts from,
                and the rule by which the regularization changes. By default,
                `ilqr.regularization.adaptive()`.
            line_search: Selects the step size of each iteration. By default,
                `ilqr.line_search.parallel()`.
        """
        return NumPyIlqr(
            model=model,
            cost_function=cost_function,
            to_states=to_states,
            to_inputs=to_inputs,
            planning_interval=planning_interval,
            padding_function=padding_function
            or cast(NumPyPaddingFunction[IS, P], NumPyZeroPadding()),
            iterations=iterations,
            derivatives=derivatives
            or NumPyCentralDifferences.create(
                model=model,
                cost_function=cost_function,
                to_states=to_states,
                to_inputs=to_inputs,
            ),
            regularization=regularization or NumPyAdaptiveRegularization.create(),
            line_search=line_search or NumPyParallelLineSearch.create(),
        )

    def __post_init__(self) -> None:
        assert self.planning_interval > 0, (
            f"The planning interval must be positive, found {self.planning_interval}."
        )
        assert self.iterations > 0, (
            f"The number of iterations must be positive, found {self.iterations}."
        )

    def step(
        self, *, nominal_input: InputSequenceT, initial_state: NumPyState
    ) -> IlqrControl[InputSequenceT, Float[Array, "I T"]]:
        """Improves `nominal_input` with iLQR iterations, starting from
        `initial_state`."""
        problem = Problem(
            transition=self.model.transition(horizon=nominal_input.horizon),
            cost_function=self.cost_function,
            to_states=self.to_states,
            to_inputs=self.to_inputs,
        )
        nominal = problem.trajectory(initial_state.array, nominal_input.array)
        optimal, costs = improved(
            problem,
            nominal,
            iterations=self.iterations,
            derivatives=self.derivatives,
            regularization=self.regularization,
            search=self.line_search,
        )
        optimal_input = nominal_input.similar(array=optimal.inputs)

        return IlqrControl(
            optimal=optimal_input,
            nominal=self._shifted(optimal_input),
            debug=IlqrDebugData(costs=np.concatenate([nominal.costs[None], costs])),
        )

    def _shifted(self, optimal_input: InputSequenceT) -> InputSequenceT:
        padding = self.padding_function(
            nominal_input=optimal_input, padding_size=self.planning_interval
        )

        return optimal_input.similar(
            array=np.concatenate(
                [optimal_input.array[self.planning_interval :], padding.array]
            )
        )
