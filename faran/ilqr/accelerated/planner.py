from typing import Any, cast
from dataclasses import dataclass

from faran.types import (
    JaxState,
    JaxStateBatch,
    JaxControlInputSequence,
    JaxControlInputBatch,
    JaxCosts,
    JaxCostFunction,
    JaxPaddingFunction,
    JaxTransitionModel,
    JaxStateBatchCreator,
    JaxControlInputBatchCreator,
    Ilqr,
    IlqrControl,
    IlqrDebugData,
    JaxIlqrDerivativeProvider,
    JaxIlqrLineSearch,
    JaxIlqrRegularization,
)
from faran.mppi import JaxZeroPadding, compiled, shift_control_left
from faran.ilqr.accelerated.automatic import JaxAutomaticDifferentiation
from faran.ilqr.accelerated.iteration import improved
from faran.ilqr.accelerated.parallel import JaxParallelLineSearch
from faran.ilqr.accelerated.problem import Problem
from faran.ilqr.accelerated.regularization import JaxAdaptiveRegularization

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp


@dataclass(kw_only=True, frozen=True)
class JaxIlqr[
    StateBatchT: JaxStateBatch,
    InputSequenceT: JaxControlInputSequence,
    InputBatchT: JaxControlInputBatch,
    PaddingT: JaxControlInputSequence = InputSequenceT,
](Ilqr[JaxState, InputSequenceT, Float[JaxArray, "I T"]]):
    """Plans control inputs with the iterative linear quadratic regulator (iLQR)."""

    model: JaxTransitionModel[StateBatchT, InputBatchT]
    cost_function: JaxCostFunction[InputBatchT, StateBatchT, JaxCosts]
    to_states: JaxStateBatchCreator[StateBatchT]
    to_inputs: JaxControlInputBatchCreator[InputBatchT]
    planning_interval: int
    padding_function: JaxPaddingFunction[InputSequenceT, PaddingT]
    iterations: int
    derivatives: JaxIlqrDerivativeProvider
    regularization: JaxIlqrRegularization
    line_search: JaxIlqrLineSearch

    @staticmethod
    def create[
        SB: JaxStateBatch,
        IS: JaxControlInputSequence,
        IB: JaxControlInputBatch,
        P: JaxControlInputSequence = IS,
    ](
        *,
        model: JaxTransitionModel[SB, IB],
        cost_function: JaxCostFunction[IB, SB, JaxCosts],
        to_states: JaxStateBatchCreator[SB],
        to_inputs: JaxControlInputBatchCreator[IB],
        planning_interval: int = 1,
        padding_function: JaxPaddingFunction[IS, P] | None = None,
        iterations: int = 1,
        derivatives: JaxIlqrDerivativeProvider | None = None,
        regularization: JaxIlqrRegularization | None = None,
        line_search: JaxIlqrLineSearch | None = None,
    ) -> "JaxIlqr[SB, IS, IB, P]":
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
                computed with `ilqr.derivatives.automatic()`.
            regularization: The regularization that each planner step starts from,
                and the rule by which the regularization changes. By default,
                `ilqr.regularization.adaptive()`.
            line_search: Selects the step size of each iteration. By default,
                `ilqr.line_search.parallel()`.
        """
        return JaxIlqr(
            model=model,
            cost_function=cost_function,
            to_states=to_states,
            to_inputs=to_inputs,
            planning_interval=planning_interval,
            padding_function=padding_function
            or cast(JaxPaddingFunction[IS, P], JaxZeroPadding()),
            iterations=iterations,
            derivatives=derivatives
            or JaxAutomaticDifferentiation.create(
                model=model,
                cost_function=cost_function,
                to_states=to_states,
                to_inputs=to_inputs,
            ),
            regularization=regularization or JaxAdaptiveRegularization.create(),
            line_search=line_search or JaxParallelLineSearch.create(),
        )

    def __post_init__(self) -> None:
        assert self.planning_interval > 0, (
            f"The planning interval must be positive, found {self.planning_interval}."
        )
        assert self.iterations > 0, (
            f"The number of iterations must be positive, found {self.iterations}."
        )

    def step(
        self, *, nominal_input: InputSequenceT, initial_state: JaxState
    ) -> IlqrControl[InputSequenceT, Float[JaxArray, "I T"]]:
        """Improves `nominal_input` with iLQR iterations, starting from
        `initial_state`."""
        return step(self, nominal_input=nominal_input, initial_state=initial_state)


@compiled
def step[InputSequenceT: JaxControlInputSequence](
    planner: JaxIlqr[Any, InputSequenceT, Any, Any],
    *,
    nominal_input: InputSequenceT,
    initial_state: JaxState,
) -> IlqrControl[InputSequenceT, Float[JaxArray, "I T"]]:
    problem = Problem(
        transition=planner.model.transition(horizon=nominal_input.horizon),
        cost_function=planner.cost_function,
        to_states=planner.to_states,
        to_inputs=planner.to_inputs,
    )
    nominal = problem.trajectory(initial_state.array, nominal_input.array)
    optimal, costs = improved(
        problem,
        nominal,
        iterations=planner.iterations,
        derivatives=planner.derivatives,
        regularization=planner.regularization,
        search=planner.line_search,
    )
    optimal_input = nominal_input.similar(array=optimal.inputs)

    return IlqrControl(
        optimal=optimal_input,
        nominal=optimal_input.similar(
            array=shift_control_left(
                optimal_input.array,
                padding_array=planner.padding_function(
                    nominal_input=optimal_input,
                    padding_size=planner.planning_interval,
                ).array,
                planning_interval=planner.planning_interval,
            )
        ),
        debug=IlqrDebugData(costs=jnp.concatenate([nominal.costs[None], costs])),
    )
