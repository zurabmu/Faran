from typing import Callable, Sequence

from faran import (
    Costs,
    CostFunction,
    DynamicalModel,
    Ilqr,
    PlanarPoint,
    ilqr as create_ilqr,
    model as create_model,
    costs as create_costs,
    types,
)
from faran.types import (
    Array,
    State,
    ControlInputSequence,
    NumPyControlInputBatchCreator,
    NumPyIlqrDerivatives,
    NumPyIlqrDerivativeProvider,
    NumPyIlqrLineSearch,
    NumPyIlqrRegularization,
    NumPyIlqrSearchDirection,
)

from numtypes import array

import numpy as np
from pytest import approx

from needy import needs
from tests.dsl import backends, ilqr as data, probe, stubs

with needs.modules(probe.jax):
    from faran.types import (
        JaxControlInputBatchCreator,
        JaxIlqrDerivatives,
        JaxIlqrDerivativeProvider,
        JaxIlqrLineSearch,
        JaxIlqrRegularization,
        JaxIlqrSearchDirection,
    )


type DerivativeProvider = NumPyIlqrDerivativeProvider | JaxIlqrDerivativeProvider
type Derivatives = NumPyIlqrDerivatives | JaxIlqrDerivatives
type Regularization = NumPyIlqrRegularization | JaxIlqrRegularization
type LineSearch = NumPyIlqrLineSearch | JaxIlqrLineSearch
type SearchDirection = NumPyIlqrSearchDirection | JaxIlqrSearchDirection
type InputBatchCreator[BatchT] = (
    NumPyControlInputBatchCreator[BatchT] | JaxControlInputBatchCreator[BatchT]
)


class test_that_the_optimal_trajectory_is_found_in_one_iteration_when_dynamics_are_linear_and_costs_are_quadratic:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    cost_function=(
                        cost_function := create_costs.combined(
                            create_costs.goal(
                                goal=PlanarPoint.of(x=1.0, y=1.0),
                                position_extractor=lambda states: types.positions(
                                    x=states.array[:, 0, :], y=states.array[:, 1, :]
                                ),
                                weight=0.0,
                                terminal_weight=1.0,
                            ),
                            create_costs.comfort.control_effort(
                                weights=array([2.0, 2.0], shape=(D_u := 2,))
                            ),
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([1.0], shape=(A := 1,)).tolist()
                    ),
                    iterations=1,
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                ),
                nominal_input := types.simple.control_input_sequence.zeroes(
                    horizon=(T := 2), dimension=D_u
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 2)),
                # NOTE: In each coordinate, the final position is the sum of the inputs
                # at the two time steps. Of the pairs of inputs with the same sum, the
                # pair of equal inputs has the lowest control effort. When the input is
                # u at both time steps, the cost of the coordinate is
                # (2u - 1)² + 2u² + 2u², which is lowest at u = 0.25.
                expected_input := np.full((T, D_u), 0.25),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_input"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
        expected_input: Array,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, expected_input, atol=1e-5)


class test_that_the_debug_costs_hold_the_cost_of_each_time_step_before_and_after_each_iteration:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    cost_function=(
                        cost_function := create_costs.combined(
                            create_costs.goal(
                                goal=PlanarPoint.of(x=1.0, y=1.0),
                                position_extractor=lambda states: types.positions(
                                    x=states.array[:, 0, :], y=states.array[:, 1, :]
                                ),
                                weight=1.0,
                                terminal_weight=1.0,
                            ),
                            create_costs.comfort.control_effort(
                                weights=array([2.0, 2.0], shape=(D_u := 2,))
                            ),
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([1.0], shape=(A := 1,)).tolist()
                    ),
                    iterations=(iterations := 2),
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                ),
                model,
                cost_function,
                to_inputs,
                nominal_input := types.simple.control_input_sequence.zeroes(
                    horizon=(T := 3), dimension=D_u
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 2)),
                iterations,
            ),
        ]

    @backends.parametrize(
        [
            "planner",
            "model",
            "cost_function",
            "to_inputs",
            "nominal_input",
            "initial_state",
            "iterations",
        ],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[
        StateT: State,
        StateSequenceT,
        StateBatchT,
        InputSequenceT: ControlInputSequence,
        InputBatchT,
    ](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        cost_function: CostFunction[InputBatchT, StateBatchT, Costs],
        to_inputs: InputBatchCreator[InputBatchT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
        iterations: int,
    ) -> None:
        def costs_of(inputs: InputSequenceT) -> Array:
            batch = to_inputs(array=np.asarray(inputs)[..., np.newaxis])
            states = model.simulate(batch, initial_state)

            return np.asarray(cost_function(inputs=batch, states=states))[:, 0]

        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)
        costs = np.asarray(control.debug.costs)

        assert costs.shape == (iterations + 1, nominal_input.horizon)
        assert np.allclose(costs[0], costs_of(nominal_input), atol=1e-5)
        assert np.allclose(costs[-1], costs_of(control.optimal), atol=1e-5)


class test_that_the_cost_decreases_monotonically_over_the_iterations_when_dynamics_are_nonlinear:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.unicycle.dynamical(
                            time=types.time(step_size=0.1)
                        )
                    ),
                    cost_function=(
                        cost_function := create_costs.combined(
                            create_costs.goal(
                                goal=PlanarPoint.of(x=1.0, y=1.0),
                                position_extractor=lambda states: states.positions,
                                weight=0.0,
                                terminal_weight=1.0,
                            ),
                            create_costs.comfort.control_effort(
                                weights=array([0.1, 0.1], shape=(D_u := 2,))
                            ),
                        )
                    ),
                    to_states=(to_states := types.unicycle.state_batch.wrap),
                    to_inputs=(to_inputs := types.unicycle.control_input_batch.create),
                    iterations=5,
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array(
                            [1.0, 0.5, 0.25, 0.125], shape=(A := 4,)
                        ).tolist()
                    ),
                ),
                nominal_input := types.unicycle.control_input_sequence.zeroes(
                    horizon=(T := 10)
                ),
                initial_state := types.unicycle.state.create(x=0.0, y=0.0, heading=0.0),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)
        costs = np.asarray(control.debug.costs).sum(axis=1)
        is_monotonically_decreasing = np.all(np.diff(costs) <= 0.0)
        has_decreased = costs[-1] < costs[0]

        assert is_monotonically_decreasing
        assert has_decreased


class test_that_the_optimal_input_is_the_nominal_input_when_the_line_search_rejects_every_step_size:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types, data
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    # NOTE: The nominal input 1 is not optimal, because the cost of
                    # each time step is the squared input.
                    cost_function=(
                        cost_function := create_costs.comfort.control_effort(
                            weights=array([1.0], shape=(D_u := 1,))
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=False)
                    ),
                    iterations=1,
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[1.0], [1.0]], shape=(T := 2, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 1)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
            data=data.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_optimal_input_is_the_nominal_input_when_the_regularization_exceeds_the_maximum:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    # NOTE: The nominal input 1 is not optimal, because the cost of
                    # each time step is the squared input.
                    cost_function=(
                        cost_function := create_costs.comfort.control_effort(
                            weights=array([1.0], shape=(D_u := 1,))
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([1.0], shape=(A := 1,)).tolist()
                    ),
                    iterations=1,
                    regularization=stubs.IlqrRegularization(value=1.0, exceeded=True),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[1.0], [1.0]], shape=(T := 2, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 1)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_optimal_input_is_the_nominal_input_when_the_derivatives_of_the_cost_are_zero:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    # NOTE: With the weight 0, the cost is zero for every input, so no
                    # input has a lower cost than the nominal input.
                    cost_function=(
                        cost_function := create_costs.comfort.control_effort(
                            weights=array([0.0], shape=(D_u := 1,))
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([1.0], shape=(A := 1,)).tolist()
                    ),
                    iterations=1,
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[1.0], [1.0]], shape=(T := 2, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 1)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_cost_decreases_when_the_cost_is_not_convex_in_the_inputs:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    # NOTE: The second derivative of the cost -u² of each time step is
                    # -2. The backward pass succeeds only after the regularization is
                    # increased above 2, which the maximum allows.
                    cost_function=(
                        cost_function := create_costs.comfort.control_effort(
                            weights=array([-1.0], shape=(D_u := 1,))
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=create_derivatives(
                        model=model,
                        cost_function=cost_function,
                        to_states=to_states,
                        to_inputs=to_inputs,
                    ),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([1.0], shape=(A := 1,)).tolist()
                    ),
                    iterations=1,
                    regularization=create_ilqr.regularization.adaptive(
                        initial=0.0, maximum=1e10
                    ),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[1.0], [1.0]], shape=(T := 2, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 1)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)
        costs = np.asarray(control.debug.costs).sum(axis=1)
        has_decreased = costs[-1] < costs[0]

        assert has_decreased


class test_that_the_change_of_the_inputs_is_proportional_to_the_step_size_when_dynamics_are_linear:
    @staticmethod
    def cases(
        create_ilqr, create_derivatives, create_model, create_costs, types
    ) -> Sequence[tuple]:
        return [
            (
                full_step_planner := create_ilqr.base(
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=1.0)
                        )
                    ),
                    cost_function=(
                        cost_function := create_costs.combined(
                            create_costs.goal(
                                goal=PlanarPoint.of(x=1.0, y=1.0),
                                position_extractor=lambda states: types.positions(
                                    x=states.array[:, 0, :], y=states.array[:, 1, :]
                                ),
                                weight=0.0,
                                terminal_weight=1.0,
                            ),
                            create_costs.comfort.control_effort(
                                weights=array([2.0, 2.0], shape=(D_u := 2,))
                            ),
                        )
                    ),
                    to_states=(to_states := types.simple.state_batch.wrap),
                    to_inputs=(to_inputs := types.simple.control_input_batch.create),
                    derivatives=(
                        derivatives := create_derivatives(
                            model=model,
                            cost_function=cost_function,
                            to_states=to_states,
                            to_inputs=to_inputs,
                        )
                    ),
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([1.0], shape=(A := 1,)).tolist()
                    ),
                    iterations=1,
                    regularization=(
                        regularization := create_ilqr.regularization.adaptive(
                            initial=0.0
                        )
                    ),
                ),
                # NOTE: With linear dynamics, the states of the trajectory differ from
                # the nominal states in proportion to the step size. The feedback gains
                # then change the inputs in proportion to the step size too.
                half_step_planner := create_ilqr.base(
                    model=model,
                    cost_function=cost_function,
                    to_states=to_states,
                    to_inputs=to_inputs,
                    derivatives=derivatives,
                    line_search=create_ilqr.line_search.parallel(
                        step_sizes=array([0.5], shape=(A,)).tolist()
                    ),
                    iterations=1,
                    regularization=regularization,
                ),
                nominal_input := types.simple.control_input_sequence.zeroes(
                    horizon=(T := 2), dimension=D_u
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 2)),
            ),
        ]

    @backends.parametrize(
        ["full_step_planner", "half_step_planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        full_step_planner: Ilqr[StateT, InputSequenceT],
        half_step_planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        full_step = full_step_planner.step(
            nominal_input=nominal_input, initial_state=initial_state
        )
        half_step = half_step_planner.step(
            nominal_input=nominal_input, initial_state=initial_state
        )
        full_change = np.asarray(full_step.optimal) - np.asarray(nominal_input)
        half_change = np.asarray(half_step.optimal) - np.asarray(nominal_input)
        inputs_changed = not np.allclose(full_change, 0.0)

        assert inputs_changed
        assert np.allclose(half_change, 0.5 * full_change)


class test_that_the_next_nominal_input_is_the_optimal_input_shifted_by_the_planning_interval_and_padded:
    @staticmethod
    def cases(create_ilqr, create_model, create_costs, types, data) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=create_model.integrator.dynamical(
                        time=types.time(step_size=1.0)
                    ),
                    cost_function=create_costs.comfort.control_effort(
                        weights=array([1.0], shape=(D_u := 1,))
                    ),
                    to_states=types.simple.state_batch.wrap,
                    to_inputs=types.simple.control_input_batch.create,
                    planning_interval=(planning_interval := 2),
                    padding_function=stubs.PaddingFunction.returns(
                        types.simple.control_input_sequence.create(
                            array([[9.0], [9.0]], shape=(planning_interval, D_u))
                        ),
                        when_nominal_input_is=(
                            nominal_input := types.simple.control_input_sequence.create(
                                array([[1.0], [2.0], [3.0]], shape=(T := 3, D_u))
                            )
                        ),
                        and_padding_size_is=planning_interval,
                    ),
                    # NOTE: The line search rejects every step size, so the optimal
                    # input is the nominal input.
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=False)
                    ),
                ),
                nominal_input,
                initial_state := types.simple.state.zeroes(dimension=(D_x := 1)),
                expected_nominal_input := array([[3.0], [9.0], [9.0]], shape=(T, D_u)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_nominal_input"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
            data=data.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
        expected_nominal_input: Array,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.nominal, expected_nominal_input)


class test_that_the_default_derivative_provider_computes_the_derivatives_of_a_linear_model_with_quadratic_costs:
    @staticmethod
    def cases(
        create_derivatives, create_model, create_costs, types, data, tolerance
    ) -> Sequence[tuple]:
        return [
            (
                derivatives := create_derivatives(
                    model=create_model.integrator.dynamical(
                        time=types.time(step_size=0.5)
                    ),
                    cost_function=create_costs.combined(
                        create_costs.goal(
                            goal=PlanarPoint.of(x=0.0, y=0.0),
                            position_extractor=lambda states: types.positions(
                                x=states.array[:, 0, :], y=states.array[:, 1, :]
                            ),
                            weight=1.0,
                            terminal_weight=0.0,
                        ),
                        create_costs.comfort.control_effort(
                            weights=array([1.0, 2.0], shape=(D_u := 2,))
                        ),
                    ),
                    to_states=types.simple.state_batch.wrap,
                    to_inputs=types.simple.control_input_batch.create,
                ),
                initial_state := data.array([0.0, 0.0], shape=(D_x := 2,)),
                states := data.array([[0.5, 0.0], [0.5, 0.5]], shape=(T := 2, D_x)),
                inputs := data.array([[1.0, 0.0], [0.0, 1.0]], shape=(T, D_u)),
                # NOTE: With a time step of 0.5 seconds, the integrator adds half of
                # the input to the state. The cost of each time step is the sum of the
                # squared state components and the weighted squared input components.
                # The first derivatives of the cost are then twice the state and twice
                # the weighted input.
                expected := NumPyIlqrDerivatives(
                    transition_states=array(
                        [np.eye(D_x), np.eye(D_x)], shape=(T, D_x, D_x)
                    ),
                    transition_inputs=array(
                        [0.5 * np.eye(D_x, D_u), 0.5 * np.eye(D_x, D_u)],
                        shape=(T, D_x, D_u),
                    ),
                    cost_states=array([[1.0, 0.0], [1.0, 1.0]], shape=(T, D_x)),
                    cost_inputs=array([[2.0, 0.0], [0.0, 4.0]], shape=(T, D_u)),
                    cost_states_states=array(
                        [2.0 * np.eye(D_x), 2.0 * np.eye(D_x)], shape=(T, D_x, D_x)
                    ),
                    cost_inputs_inputs=array(
                        [np.diag([2.0, 4.0]), np.diag([2.0, 4.0])],
                        shape=(T, D_u, D_u),
                    ),
                ),
                tolerance,
            ),
        ]

    @backends.parametrize(
        ["derivatives", "initial_state", "states", "inputs", "expected", "tolerance"],
        numpy=cases(
            create_derivatives=create_ilqr.numpy.derivatives.central_differences,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
            data=data.numpy,
            tolerance=1e-6,
        ),
        jax=lambda cases=cases: cases(
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
            data=data.jax,
            tolerance=1e-6,
        ),
    )
    def test(
        self,
        derivatives: DerivativeProvider,
        initial_state: Array,
        states: Array,
        inputs: Array,
        expected: NumPyIlqrDerivatives,
        tolerance: float,
    ) -> None:
        actual: Derivatives = derivatives(
            initial_state=initial_state, states=states, inputs=inputs
        )

        assert np.allclose(
            actual.transition_states, expected.transition_states, atol=tolerance
        )
        assert np.allclose(
            actual.transition_inputs, expected.transition_inputs, atol=tolerance
        )
        assert np.allclose(actual.cost_states, expected.cost_states, atol=tolerance)
        assert np.allclose(actual.cost_inputs, expected.cost_inputs, atol=tolerance)
        assert np.allclose(
            actual.cost_states_states, expected.cost_states_states, atol=tolerance
        )
        assert np.allclose(
            actual.cost_inputs_inputs, expected.cost_inputs_inputs, atol=tolerance
        )


class test_that_the_parallel_line_search_selects_the_step_size_whose_trajectory_has_the_lowest_cost:
    @staticmethod
    def cases(create_ilqr, data) -> Sequence[tuple]:
        return [
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=(
                        step_sizes := array([1.0, 0.5, 0.25], shape=(A := 3,)).tolist()
                    )
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([9.0, 7.0, 8.0], shape=(A,)),
                    when_step_sizes_are=step_sizes,
                    nominal_cost=data.scalar(10.0),
                ),
                expected_step_size := 0.5,
            ),
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=(
                        step_sizes := array([1.0, 0.5, 0.25], shape=(A := 3,)).tolist()
                    )
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([np.nan, 9.5, 9.8], shape=(A,)),
                    when_step_sizes_are=step_sizes,
                    nominal_cost=data.scalar(10.0),
                ),
                expected_step_size := 0.5,
            ),
        ]

    @backends.parametrize(
        ["line_search", "direction", "expected_step_size"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        line_search: LineSearch,
        direction: SearchDirection,
        expected_step_size: float,
    ) -> None:
        selection = line_search.search(direction)

        assert selection.step_size == expected_step_size
        assert selection.accepted


class test_that_the_parallel_line_search_accepts_no_step_size_when_no_trajectory_costs_less_than_the_nominal_trajectory:
    @staticmethod
    def cases(create_ilqr, data) -> Sequence[tuple]:
        return [
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=(
                        step_sizes := array([1.0, 0.5, 0.25], shape=(A := 3,)).tolist()
                    )
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([11.0, 10.5, 10.2], shape=(A,)),
                    when_step_sizes_are=step_sizes,
                    nominal_cost=data.scalar(10.0),
                ),
            ),
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=(
                        step_sizes := array([1.0, 0.5, 0.25], shape=(A := 3,)).tolist()
                    )
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([np.nan, np.nan, np.nan], shape=(A,)),
                    when_step_sizes_are=step_sizes,
                    nominal_cost=data.scalar(10.0),
                ),
            ),
        ]

    @backends.parametrize(
        ["line_search", "direction"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(self, line_search: LineSearch, direction: SearchDirection) -> None:
        assert not line_search.search(direction).accepted


class test_that_the_adaptive_regularization_is_at_the_minimum_after_the_first_increase:
    @staticmethod
    def cases(create_ilqr, data) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=(minimum := 0.01), maximum=100.0, factor=2.0
                ),
                increase := lambda regularization: regularization.after_line_search(
                    accepted=data.boolean(False),
                    actual_reduction=data.scalar(-1.0),
                    expected_reduction=data.scalar(1.0),
                ),
                minimum,
            ),
        ]

    @backends.parametrize(
        ["regularization", "increase", "minimum"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        regularization: Regularization,
        increase: Callable[[Regularization], Regularization],
        minimum: float,
    ) -> None:
        assert regularization.value == 0.0
        assert increase(regularization).value == approx(minimum)


class test_that_the_adaptive_regularization_decreases_from_the_initial_value_after_an_accepted_line_search:
    @staticmethod
    def cases(create_ilqr, data) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=1.0, minimum=0.01, maximum=100.0, factor=2.0
                ),
                decrease := lambda regularization: regularization.after_line_search(
                    accepted=data.boolean(True),
                    actual_reduction=data.scalar(1.0),
                    expected_reduction=data.scalar(1.0),
                ),
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        regularization: Regularization,
        decrease: Callable[[Regularization], Regularization],
    ) -> None:
        decreased = decrease(regularization)
        is_positive = decreased.value > 0.0
        has_decreased = decreased.value < regularization.value

        assert is_positive
        assert has_decreased


class test_that_the_adaptive_regularization_exceeds_the_maximum_after_repeated_increases:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                ),
                increase_count := 10,
            ),
        ]

    @backends.parametrize(
        ["regularization", "increase_count"],
        numpy=cases(create_ilqr=create_ilqr.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(self, regularization: Regularization, increase_count: int) -> None:
        increased = regularization.increased()

        assert not increased.exceeded

        for _ in range(increase_count):
            increased = increased.increased()

        assert increased.exceeded


class test_that_consecutive_increases_multiply_the_adaptive_regularization_by_growing_factors:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                ),
            ),
        ]

    @backends.parametrize(
        ["regularization"],
        numpy=cases(create_ilqr=create_ilqr.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(self, regularization: Regularization) -> None:
        first = regularization.increased()
        second = first.increased()
        third = second.increased()

        first_factor = second.value / first.value
        second_factor = third.value / second.value
        factors_grow = 1.0 < first_factor < second_factor

        assert factors_grow


class test_that_consecutive_decreases_after_increases_divide_the_adaptive_regularization_by_growing_factors:
    @staticmethod
    def cases(create_ilqr, data) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                )
                .increased()
                .increased()
                .increased(),
                decrease := lambda regularization: regularization.after_line_search(
                    accepted=data.boolean(True),
                    actual_reduction=data.scalar(1.0),
                    expected_reduction=data.scalar(1.0),
                ),
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        regularization: Regularization,
        decrease: Callable[[Regularization], Regularization],
    ) -> None:
        first = decrease(regularization)
        second = decrease(first)

        first_divisor = regularization.value / first.value
        second_divisor = first.value / second.value
        divisors_grow = 1.0 < first_divisor < second_divisor

        assert divisors_grow


class test_that_the_adaptive_regularization_is_zero_after_a_decrease_below_the_minimum:
    @staticmethod
    def cases(create_ilqr, data) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                ).increased(),
                decrease := lambda regularization: regularization.after_line_search(
                    accepted=data.boolean(True),
                    actual_reduction=data.scalar(1.0),
                    expected_reduction=data.scalar(1.0),
                ),
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        regularization: Regularization,
        decrease: Callable[[Regularization], Regularization],
    ) -> None:
        assert decrease(regularization).value == 0.0
