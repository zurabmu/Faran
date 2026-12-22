from typing import Callable, Sequence

from faran import (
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


class test_that_the_optimum_is_reached_in_one_iteration_when_dynamics_are_linear_and_costs_are_quadratic:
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
                # NOTE: In each coordinate, the final position is x = u_1 + u_2, and
                # the cost is (x - 1)² + 2 u_1² + 2 u_2². The derivative of the cost
                # with respect to u_t is 2 (x - 1) + 4 u_t, which is zero when
                # u_t = (1 - x) / 2. Then x = u_1 + u_2 = 2 (1 - x) / 2 = 1 - x, so
                # x = 0.5 and every input is 0.25.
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
                    iterations=(iterations := 2),
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                ),
                nominal_input := types.simple.control_input_sequence.zeroes(
                    horizon=(T := 2), dimension=D_u
                ),
                initial_state := types.simple.state.zeroes(dimension=(D_x := 2)),
                # NOTE: Before the first iteration, every input is zero, so only the
                # last time step has a cost: the squared distance 2 from (0, 0) to the
                # goal (1, 1). After each iteration, every input is at the optimum
                # 0.25, and the control effort 2 (0.25² + 0.25²) = 0.25 is part of the
                # cost of both time steps. The cost of the last time step also includes
                # the squared distance 0.5 from (0.5, 0.5) to the goal.
                expected_costs := array(
                    [[0.0, 2.0], [0.25, 0.75], [0.25, 0.75]],
                    shape=(iterations + 1, T),
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_costs"],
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
        expected_costs: Array,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.debug.costs, expected_costs, atol=1e-5)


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

        assert np.all(np.diff(costs) <= 0.0)
        assert costs[-1] < costs[0]


class test_that_the_nominal_input_is_kept_when_the_line_search_rejects_every_step_size:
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
                    iterations=1,
                    # NOTE: The derivatives of the control effort u² at the input 0.5
                    # are 1 and 2, so the cost change d + d² for a change d of the
                    # input is lowest at d = -0.5. If the line search accepted the step
                    # size 1, the input would move from 0.5 to 0.
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            transition_states=data.array(
                                [[[1.0]]], shape=(T := 1, D_x := 1, D_x)
                            ),
                            transition_inputs=data.array(
                                [[[1.0]]], shape=(T, D_x, D_u)
                            ),
                            cost_states=data.array([[0.0]], shape=(T, D_x)),
                            cost_inputs=data.array([[1.0]], shape=(T, D_u)),
                            cost_states_states=data.array(
                                [[[0.0]]], shape=(T, D_x, D_x)
                            ),
                            cost_inputs_inputs=data.array(
                                [[[2.0]]], shape=(T, D_u, D_u)
                            ),
                        ),
                        when_initial_state_is=data.array([0.0], shape=(D_x,)),
                        and_states_are=data.array([[0.5]], shape=(T, D_x)),
                        and_inputs_are=data.array([[0.5]], shape=(T, D_u)),
                        call_during_step=data.call_during_step,
                    ),
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=False),
                        when_nominal_cost_is=data.scalar(0.25),
                        call_during_step=data.call_during_step,
                    ),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[0.5]], shape=(T, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=D_x),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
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
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_input_change_is_scaled_by_the_selected_step_size:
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
                    iterations=1,
                    # NOTE: The derivatives of the control effort u² at the input 0.5
                    # are 1 and 2, so the cost change d + d² for a change d of the
                    # input is lowest at d = -0.5. The line search selects the step
                    # size 0.5, so the input changes by -0.25.
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            transition_states=data.array(
                                [[[1.0]]], shape=(T := 1, D_x := 1, D_x)
                            ),
                            transition_inputs=data.array(
                                [[[1.0]]], shape=(T, D_x, D_u)
                            ),
                            cost_states=data.array([[0.0]], shape=(T, D_x)),
                            cost_inputs=data.array([[1.0]], shape=(T, D_u)),
                            cost_states_states=data.array(
                                [[[0.0]]], shape=(T, D_x, D_x)
                            ),
                            cost_inputs_inputs=data.array(
                                [[[2.0]]], shape=(T, D_u, D_u)
                            ),
                        ),
                        when_initial_state_is=data.array([0.0], shape=(D_x,)),
                        and_states_are=data.array([[0.5]], shape=(T, D_x)),
                        and_inputs_are=data.array([[0.5]], shape=(T, D_u)),
                        call_during_step=data.call_during_step,
                    ),
                    regularization=create_ilqr.regularization.adaptive(initial=0.0),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=0.5, accepted=True),
                        when_nominal_cost_is=data.scalar(0.25),
                        call_during_step=data.call_during_step,
                    ),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[0.5]], shape=(T, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=D_x),
                expected_input := array([[0.25]], shape=(T, D_u)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_input"],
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
        expected_input: Array,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, expected_input)


class test_that_the_nominal_input_is_kept_when_the_regularization_exceeds_its_maximum:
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
                    iterations=1,
                    # NOTE: The derivatives of the control effort u² at the input 0.5
                    # are 1 and 2. With the regularization μ = 2, the regularized cost
                    # change d + ½ (2 + 2) d² for a change d of the input is lowest at
                    # d = -0.25, so an iteration with the accepted step size 1 would
                    # move the input from 0.5 to 0.25.
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            transition_states=data.array(
                                [[[1.0]]], shape=(T := 1, D_x := 1, D_x)
                            ),
                            transition_inputs=data.array(
                                [[[1.0]]], shape=(T, D_x, D_u)
                            ),
                            cost_states=data.array([[0.0]], shape=(T, D_x)),
                            cost_inputs=data.array([[1.0]], shape=(T, D_u)),
                            cost_states_states=data.array(
                                [[[0.0]]], shape=(T, D_x, D_x)
                            ),
                            cost_inputs_inputs=data.array(
                                [[[2.0]]], shape=(T, D_u, D_u)
                            ),
                        ),
                        when_initial_state_is=data.array([0.0], shape=(D_x,)),
                        and_states_are=data.array([[0.5]], shape=(T, D_x)),
                        and_inputs_are=data.array([[0.5]], shape=(T, D_u)),
                        call_during_step=data.call_during_step,
                    ),
                    regularization=stubs.IlqrRegularization(value=2.0, exceeded=True),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=True),
                        when_nominal_cost_is=data.scalar(0.25),
                        call_during_step=data.call_during_step,
                    ),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[0.5]], shape=(T, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=D_x),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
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
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_nominal_input_is_kept_when_the_derivatives_of_the_cost_are_zero:
    @staticmethod
    def cases(create_ilqr, create_model, create_costs, types, data) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=create_model.integrator.dynamical(
                        time=types.time(step_size=1.0)
                    ),
                    cost_function=create_costs.comfort.control_effort(
                        weights=array([0.0], shape=(D_u := 1,))
                    ),
                    to_states=types.simple.state_batch.wrap,
                    to_inputs=types.simple.control_input_batch.create,
                    iterations=1,
                    # NOTE: The control effort with the weight 0 has zero derivatives.
                    # With the regularization μ = 1, the regularized cost change ½ d²
                    # for a change d of the input is lowest at d = 0.
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            transition_states=data.array(
                                [[[1.0]]], shape=(T := 1, D_x := 1, D_x)
                            ),
                            transition_inputs=data.array(
                                [[[1.0]]], shape=(T, D_x, D_u)
                            ),
                            cost_states=data.array([[0.0]], shape=(T, D_x)),
                            cost_inputs=data.array([[0.0]], shape=(T, D_u)),
                            cost_states_states=data.array(
                                [[[0.0]]], shape=(T, D_x, D_x)
                            ),
                            cost_inputs_inputs=data.array(
                                [[[0.0]]], shape=(T, D_u, D_u)
                            ),
                        ),
                        when_initial_state_is=data.array([0.0], shape=(D_x,)),
                        and_states_are=data.array([[0.5]], shape=(T, D_x)),
                        and_inputs_are=data.array([[0.5]], shape=(T, D_u)),
                        call_during_step=data.call_during_step,
                    ),
                    regularization=create_ilqr.regularization.adaptive(initial=1.0),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=True),
                        when_nominal_cost_is=data.scalar(0.0),
                        call_during_step=data.call_during_step,
                    ),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[0.5]], shape=(T, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=D_x),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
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
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_a_failed_backward_pass_is_repeated_with_a_larger_regularization:
    @staticmethod
    def cases(create_ilqr, create_model, create_costs, types, data) -> Sequence[tuple]:
        return [
            (
                planner := create_ilqr.base(
                    model=create_model.integrator.dynamical(
                        time=types.time(step_size=1.0)
                    ),
                    cost_function=create_costs.comfort.control_effort(
                        weights=array([-1.0], shape=(D_u := 1,))
                    ),
                    to_states=types.simple.state_batch.wrap,
                    to_inputs=types.simple.control_input_batch.create,
                    iterations=1,
                    # NOTE: The derivatives of the cost -u² at the input 0.5 are -1 and
                    # -2, so the cost change -d - d² for a change d of the input has no
                    # minimum, and the backward pass fails with the regularization
                    # μ = 0. After the increase, μ is the minimum 4, and the regularized
                    # cost change -d + ½ (-2 + 4) d² is lowest at d = 0.5.
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            transition_states=data.array(
                                [[[1.0]]], shape=(T := 1, D_x := 1, D_x)
                            ),
                            transition_inputs=data.array(
                                [[[1.0]]], shape=(T, D_x, D_u)
                            ),
                            cost_states=data.array([[0.0]], shape=(T, D_x)),
                            cost_inputs=data.array([[-1.0]], shape=(T, D_u)),
                            cost_states_states=data.array(
                                [[[0.0]]], shape=(T, D_x, D_x)
                            ),
                            cost_inputs_inputs=data.array(
                                [[[-2.0]]], shape=(T, D_u, D_u)
                            ),
                        ),
                        when_initial_state_is=data.array([0.0], shape=(D_x,)),
                        and_states_are=data.array([[0.5]], shape=(T, D_x)),
                        and_inputs_are=data.array([[0.5]], shape=(T, D_u)),
                        call_during_step=data.call_during_step,
                    ),
                    regularization=create_ilqr.regularization.adaptive(
                        initial=0.0, minimum=4.0, maximum=100.0, factor=2.0
                    ),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=True),
                        when_nominal_cost_is=data.scalar(-0.25),
                        call_during_step=data.call_during_step,
                    ),
                ),
                nominal_input := types.simple.control_input_sequence.create(
                    array([[0.5]], shape=(T, D_u))
                ),
                initial_state := types.simple.state.zeroes(dimension=D_x),
                expected_input := array([[1.0]], shape=(T, D_u)),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_input"],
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
        expected_input: Array,
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, expected_input)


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
                        data.step_size_selection(step_size=1.0, accepted=False),
                        when_nominal_cost_is=data.scalar(14.0),
                        call_during_step=data.call_during_step,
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
                        time=types.time(step_size=0.1)
                    ),
                    cost_function=create_costs.combined(
                        create_costs.goal(
                            goal=PlanarPoint.of(x=1.0, y=1.0),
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
                states := data.array([[0.1, 0.0], [0.1, 0.1]], shape=(T := 2, D_x)),
                inputs := data.array([[1.0, 0.0], [0.0, 1.0]], shape=(T, D_u)),
                expected := NumPyIlqrDerivatives(
                    transition_states=array(
                        [np.eye(D_x), np.eye(D_x)], shape=(T, D_x, D_x)
                    ),
                    transition_inputs=array(
                        [0.1 * np.eye(D_x, D_u), 0.1 * np.eye(D_x, D_u)],
                        shape=(T, D_x, D_u),
                    ),
                    cost_states=array([[-1.8, -2.0], [-1.8, -1.8]], shape=(T, D_x)),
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
                # NOTE: In the schedule of Tassa, Erez and Todorov (2012), the first
                # decrease divides the regularization μ by the factor 2.
                expected_value := 0.5,
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease", "expected_value"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        regularization: Regularization,
        decrease: Callable[[Regularization], Regularization],
        expected_value: float,
    ) -> None:
        assert decrease(regularization).value == expected_value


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
                # NOTE: In the schedule of Tassa, Erez and Todorov (2012), an increase
                # from zero sets the regularization μ to the minimum. The factor by
                # which an increase multiplies μ starts at 2 and doubles with each
                # consecutive increase, so the second and third increases multiply μ
                # by 4 and by 8.
                expected_values := [0.01, 0.04, 0.32],
            ),
        ]

    @backends.parametrize(
        ["regularization", "expected_values"],
        numpy=cases(create_ilqr=create_ilqr.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(
        self, regularization: Regularization, expected_values: list[float]
    ) -> None:
        first = regularization.increased()
        second = first.increased()
        third = second.increased()

        assert [first.value, second.value, third.value] == approx(expected_values)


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
                # NOTE: After the three increases, the regularization μ is 0.32. In
                # the schedule of Tassa, Erez and Todorov (2012), the first decrease
                # after an increase divides μ by 2, and the divisor doubles with each
                # consecutive decrease. μ is set to zero when a decrease takes μ below
                # the minimum of 0.01.
                expected_values := [0.16, 0.04, 0.0],
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease", "expected_values"],
        numpy=cases(create_ilqr=create_ilqr.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax, data=data.jax),
    )
    def test(
        self,
        regularization: Regularization,
        decrease: Callable[[Regularization], Regularization],
        expected_values: list[float],
    ) -> None:
        first = decrease(regularization)
        second = decrease(first)
        third = decrease(second)

        assert [first.value, second.value, third.value] == approx(expected_values)
