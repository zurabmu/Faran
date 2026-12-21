from typing import Callable, Sequence

from faran import (
    Ilqr,
    PlanarPoint,
    PlanarPose,
    ilqr as create_ilqr,
    model as create_model,
    costs as create_costs,
    extract as create_extract,
    trajectory as create_trajectory,
    padding,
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
    NumPyPaddingFunction,
)

import numpy as np
from pytest import approx

from needy import needs
from tests.dsl import backends, ilqr as data, probe, serial, stubs

with needs.modules(probe.jax):
    from faran.types import (
        JaxIlqrDerivatives,
        JaxIlqrDerivativeProvider,
        JaxIlqrLineSearch,
        JaxIlqrRegularization,
        JaxIlqrSearchDirection,
        JaxPaddingFunction,
    )

    import jax.numpy as jnp

type DerivativeProvider = NumPyIlqrDerivativeProvider | JaxIlqrDerivativeProvider
type Derivatives = NumPyIlqrDerivatives | JaxIlqrDerivatives
type Regularization = NumPyIlqrRegularization | JaxIlqrRegularization
type LineSearch = NumPyIlqrLineSearch | JaxIlqrLineSearch
type SearchDirection = NumPyIlqrSearchDirection | JaxIlqrSearchDirection
type PaddingFunction = NumPyPaddingFunction | JaxPaddingFunction


def planner_tracking_a_cart_position(
    *,
    create_ilqr,
    create_costs,
    create_extract,
    create_trajectory,
    types,
    serial,
    horizon: int,
    planning_interval: int = 1,
    padding_function: PaddingFunction | None = None,
    iterations: int = 1,
    derivatives: DerivativeProvider | None = None,
    regularization: Regularization | None = None,
    line_search: LineSearch | None = None,
):
    # NOTE: A cart that slides along x is not affected by gravity, so the dynamics are
    # linear, and the tracking cost of the cart position is quadratic.
    cart = serial.chain_on_rail(
        links=[],
        cart_mass=2.0,
        gravity=9.81,
        time=(time := types.time(step_size=0.1)),
        substep_count=1,
    )
    target = create_trajectory.planar.pose.constant(PlanarPose.of(x=1.0))

    return create_ilqr.base(
        model=cart,
        cost_function=create_costs.combined(
            create_costs.tracking.planar_pose(
                reference=create_costs.tracking.reference.external(
                    target.query(time.at(np.arange(1, horizon + 1)))
                ),
                frame=create_extract.serial.frame(cart, link=1),
                time=time,
                position_weights={"along": 10.0, "across": 10.0},
                velocity_weights={"x": 1.0},
            ),
            create_costs.comfort.control_effort(weights=np.array([0.01])),
        ),
        to_states=types.serial.state_batch.wrap,
        to_inputs=types.simple.control_input_batch.create,
        planning_interval=planning_interval,
        padding_function=padding_function,
        iterations=iterations,
        derivatives=derivatives,
        regularization=regularization,
        line_search=line_search,
    )


def planner_moving_an_integrator_to_a_goal(
    *,
    create_ilqr,
    create_model,
    create_costs,
    types,
    iterations: int,
):
    # NOTE: The integrator moves by the time step size times the input, and the costs
    # are the squared distance of the final position to the goal and the squared
    # inputs, so the dynamics are linear and the costs are quadratic.
    return create_ilqr.base(
        model=create_model.integrator.dynamical(time=types.time(step_size=0.1)),
        cost_function=create_costs.combined(
            create_costs.goal(
                goal=PlanarPoint.of(x=1.0, y=1.0),
                position_extractor=lambda states: types.positions(
                    x=states.array[:, 0, :], y=states.array[:, 1, :]
                ),
                weight=0.0,
                terminal_weight=1.0,
            ),
            create_costs.comfort.control_effort(weights=np.array([0.1, 0.1])),
        ),
        to_states=types.simple.state_batch.wrap,
        to_inputs=types.simple.control_input_batch.create,
        iterations=iterations,
        regularization=create_ilqr.regularization.adaptive(initial=0.0),
    )


class test_that_the_optimum_is_reached_in_one_iteration_when_dynamics_are_linear_and_costs_are_quadratic:
    @staticmethod
    def cases(create_ilqr, create_model, create_costs, types) -> Sequence[tuple]:
        return [
            (
                planner := planner_moving_an_integrator_to_a_goal(
                    create_ilqr=create_ilqr,
                    create_model=create_model,
                    create_costs=create_costs,
                    types=types,
                    iterations=1,
                ),
                nominal_input := types.simple.control_input_sequence.zeroes(
                    horizon=(horizon := 10), dimension=2
                ),
                initial_state := types.simple.state.zeroes(dimension=2),
                # NOTE: Inputs with the same sum move the integrator to the same final
                # position, and equal inputs have the lowest effort. When every input
                # is u, the cost of each coordinate is (u - 1)² + u², which is lowest
                # at u = 0.5.
                expected_input := np.full((horizon, 2), 0.5),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_input"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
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
    def cases(create_ilqr, create_model, create_costs, types) -> Sequence[tuple]:
        return [
            (
                planner := planner_moving_an_integrator_to_a_goal(
                    create_ilqr=create_ilqr,
                    create_model=create_model,
                    create_costs=create_costs,
                    types=types,
                    iterations=2,
                ),
                nominal_input := types.simple.control_input_sequence.zeroes(
                    horizon=10, dimension=2
                ),
                initial_state := types.simple.state.zeroes(dimension=2),
                # NOTE: Before the first iteration, every input is zero, and the final
                # position is at a squared distance of 2 from the goal. After each
                # iteration, every input is 0.5 in each coordinate, which costs 0.05,
                # and the final position is at a squared distance of 0.5.
                expected_costs := np.array(
                    [
                        [*[0.0] * 9, 2.0],
                        [*[0.05] * 9, 0.55],
                        [*[0.05] * 9, 0.55],
                    ]
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_costs"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_model=create_model.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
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


class test_that_the_nominal_input_is_kept_when_the_line_search_rejects_every_step_size:
    @staticmethod
    def cases(
        create_ilqr,
        create_costs,
        create_extract,
        create_trajectory,
        types,
        serial,
        data,
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=(horizon := 20),
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=False),
                        callback=data.callback,
                    ),
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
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


class test_that_the_next_nominal_input_is_the_optimal_input_shifted_by_the_planning_interval_and_padded:
    @staticmethod
    def cases(
        create_ilqr,
        create_costs,
        create_extract,
        create_trajectory,
        types,
        serial,
        padding,
        data,
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=5,
                    planning_interval=2,
                    padding_function=padding.zero(),
                    # NOTE: The line search rejects every step size, so the optimal
                    # input is the nominal input.
                    line_search=stubs.IlqrLineSearch.returns(
                        data.step_size_selection(step_size=1.0, accepted=False),
                        callback=data.callback,
                    ),
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
                expected_nominal_input := np.array([[3.0], [4.0], [5.0], [0.0], [0.0]]),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state", "expected_nominal_input"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
            padding=padding.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
            padding=padding.jax,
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


class test_that_one_line_search_is_done_in_each_iteration_when_every_step_size_is_rejected:
    @staticmethod
    def cases(
        create_ilqr,
        create_costs,
        create_extract,
        create_trajectory,
        types,
        serial,
        data,
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=(horizon := 20),
                    iterations=(iterations := 3),
                    line_search=(
                        line_search := stubs.IlqrLineSearch.returns(
                            data.step_size_selection(step_size=1.0, accepted=False),
                            callback=data.callback,
                        )
                    ),
                ),
                line_search,
                iterations,
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "line_search", "iterations", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
            data=data.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        line_search: stubs.IlqrLineSearch,
        iterations: int,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert line_search.search_count == iterations


class test_that_no_line_search_is_done_when_the_regularization_exceeds_its_maximum:
    @staticmethod
    def cases(
        create_ilqr,
        create_costs,
        create_extract,
        create_trajectory,
        types,
        serial,
        data,
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=(horizon := 20),
                    iterations=3,
                    regularization=stubs.IlqrRegularization(value=1e12, exceeded=True),
                    line_search=(
                        line_search := stubs.IlqrLineSearch.returns(
                            data.step_size_selection(step_size=1.0, accepted=False),
                            callback=data.callback,
                        )
                    ),
                ),
                line_search,
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "line_search", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
            data=data.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        line_search: stubs.IlqrLineSearch,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert line_search.search_count == 0


class test_that_the_nominal_input_is_kept_when_the_regularization_exceeds_its_maximum:
    @staticmethod
    def cases(
        create_ilqr, create_costs, create_extract, create_trajectory, types, serial
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=(horizon := 20),
                    regularization=stubs.IlqrRegularization(value=1e12, exceeded=True),
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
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


class test_that_the_nominal_input_is_kept_when_the_derivatives_are_zero:
    @staticmethod
    def cases(
        create_ilqr,
        create_costs,
        create_extract,
        create_trajectory,
        types,
        serial,
        data,
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=(horizon := 20),
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            horizon=horizon,
                            state_dimension=2,
                            input_dimension=1,
                            cost_inputs_inputs=0.0,
                        )
                    ),
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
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
    def cases(
        create_ilqr,
        create_costs,
        create_extract,
        create_trajectory,
        types,
        serial,
        data,
    ) -> Sequence[tuple]:
        return [
            (
                planner := planner_tracking_a_cart_position(
                    create_ilqr=create_ilqr,
                    create_costs=create_costs,
                    create_extract=create_extract,
                    create_trajectory=create_trajectory,
                    types=types,
                    serial=serial,
                    horizon=(horizon := 20),
                    # NOTE: The Hessian of the cost with respect to the inputs is -1,
                    # so the backward pass fails until the regularization exceeds 1.
                    derivatives=stubs.IlqrDerivativeProvider.returns(
                        data.derivatives(
                            horizon=horizon,
                            state_dimension=2,
                            input_dimension=1,
                            cost_inputs_inputs=-1.0,
                        )
                    ),
                    regularization=create_ilqr.regularization.adaptive(
                        initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                    ),
                    line_search=(
                        line_search := stubs.IlqrLineSearch.returns(
                            data.step_size_selection(step_size=1.0, accepted=False),
                            callback=data.callback,
                        )
                    ),
                ),
                line_search,
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "line_search", "nominal_input", "initial_state"],
        numpy=cases(
            create_ilqr=create_ilqr.numpy,
            create_costs=create_costs.numpy,
            create_extract=create_extract.numpy,
            create_trajectory=create_trajectory.numpy,
            types=types.numpy,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
            data=data.jax,
        ),
    )
    def test[StateT: State, InputSequenceT: ControlInputSequence](
        self,
        planner: Ilqr[StateT, InputSequenceT],
        line_search: stubs.IlqrLineSearch,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert line_search.search_count == 1


class test_that_the_default_derivative_provider_computes_the_derivatives_of_a_linear_model_with_quadratic_costs:
    @staticmethod
    def cases(
        create_derivatives, create_model, create_costs, types, as_array, tolerance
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
                            weights=np.array([1.0, 2.0])
                        ),
                    ),
                    to_states=types.simple.state_batch.wrap,
                    to_inputs=types.simple.control_input_batch.create,
                ),
                initial_state := as_array([0.0, 0.0]),
                states := as_array([[0.1, 0.0], [0.1, 0.1]]),
                inputs := as_array([[1.0, 0.0], [0.0, 1.0]]),
                expected := NumPyIlqrDerivatives(
                    transition_states=np.array([np.eye(2), np.eye(2)]),
                    transition_inputs=np.array([0.1 * np.eye(2), 0.1 * np.eye(2)]),
                    cost_states=np.array([[-1.8, -2.0], [-1.8, -1.8]]),
                    cost_inputs=np.array([[2.0, 0.0], [0.0, 4.0]]),
                    cost_states_states=np.array([2.0 * np.eye(2), 2.0 * np.eye(2)]),
                    cost_inputs_inputs=np.array(
                        [np.diag([2.0, 4.0]), np.diag([2.0, 4.0])]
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
            as_array=np.asarray,
            tolerance=1e-6,
        ),
        jax=lambda cases=cases: cases(
            create_derivatives=create_ilqr.jax.derivatives.automatic,
            create_model=create_model.jax,
            create_costs=create_costs.jax,
            types=types.jax,
            as_array=jnp.asarray,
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
                    step_sizes=(step_sizes := [1.0, 0.5, 0.25])
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([9.0, 7.0, 8.0]),
                    when_step_sizes_are=step_sizes,
                    nominal_cost=data.scalar(10.0),
                ),
                expected_step_size := 0.5,
            ),
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=(step_sizes := [1.0, 0.5, 0.25])
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([np.nan, 9.5, 9.8]),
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
                    step_sizes=(step_sizes := [1.0, 0.5, 0.25])
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([11.0, 10.5, 10.2]),
                    when_step_sizes_are=step_sizes,
                    nominal_cost=data.scalar(10.0),
                ),
            ),
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=(step_sizes := [1.0, 0.5, 0.25])
                ),
                direction := stubs.IlqrSearchDirection.returns(
                    data.array([np.nan, np.nan, np.nan]),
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
    def cases(create_ilqr, as_scalar) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=(minimum := 0.01), maximum=100.0, factor=2.0
                ),
                increase := lambda regularization: regularization.increased(),
                minimum,
            ),
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=(minimum := 0.01), maximum=100.0, factor=2.0
                ),
                increase := lambda regularization: regularization.after_line_search(
                    accepted=as_scalar(False),
                    actual_reduction=as_scalar(-1.0),
                    expected_reduction=as_scalar(1.0),
                ),
                minimum,
            ),
        ]

    @backends.parametrize(
        ["regularization", "increase", "minimum"],
        numpy=cases(create_ilqr=create_ilqr.numpy, as_scalar=lambda value: value),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax, as_scalar=jnp.asarray
        ),
    )
    def test(
        self,
        regularization: Regularization,
        increase: Callable[[Regularization], Regularization],
        minimum: float,
    ) -> None:
        assert regularization.value == 0.0
        assert increase(regularization).value == approx(minimum)


class test_that_the_adaptive_regularization_is_zero_after_an_accepted_line_search_from_the_minimum:
    @staticmethod
    def cases(create_ilqr, as_scalar) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                ),
                decrease := lambda regularization: regularization.after_line_search(
                    accepted=as_scalar(True),
                    actual_reduction=as_scalar(1.0),
                    expected_reduction=as_scalar(1.0),
                ),
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease"],
        numpy=cases(create_ilqr=create_ilqr.numpy, as_scalar=lambda value: value),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax, as_scalar=jnp.asarray
        ),
    )
    def test(
        self,
        regularization: Regularization,
        decrease: Callable[[Regularization], Regularization],
    ) -> None:
        assert decrease(regularization.increased()).value == 0.0


class test_that_the_adaptive_regularization_decreases_from_the_initial_value_after_an_accepted_line_search:
    @staticmethod
    def cases(create_ilqr, as_scalar) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=1.0, minimum=0.01, maximum=100.0, factor=2.0
                ),
                decrease := lambda regularization: regularization.after_line_search(
                    accepted=as_scalar(True),
                    actual_reduction=as_scalar(1.0),
                    expected_reduction=as_scalar(1.0),
                ),
                expected_value := 0.5,
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease", "expected_value"],
        numpy=cases(create_ilqr=create_ilqr.numpy, as_scalar=lambda value: value),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax, as_scalar=jnp.asarray
        ),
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
    def cases(create_ilqr, as_scalar) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    initial=0.0, minimum=0.01, maximum=100.0, factor=2.0
                )
                .increased()
                .increased()
                .increased(),
                decrease := lambda regularization: regularization.after_line_search(
                    accepted=as_scalar(True),
                    actual_reduction=as_scalar(1.0),
                    expected_reduction=as_scalar(1.0),
                ),
                # NOTE: The increases end at 0.32. A decrease below the minimum of
                # 0.01 sets the regularization to zero.
                expected_values := [0.16, 0.04, 0.0],
            ),
        ]

    @backends.parametrize(
        ["regularization", "decrease", "expected_values"],
        numpy=cases(create_ilqr=create_ilqr.numpy, as_scalar=lambda value: value),
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax, as_scalar=jnp.asarray
        ),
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
