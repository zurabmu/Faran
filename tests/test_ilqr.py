from typing import Sequence

from faran import (
    PlanarPose,
    ilqr as create_ilqr,
    costs as create_costs,
    extract as create_extract,
    trajectory as create_trajectory,
    types,
)

import numpy as np
from pytest import approx

from needy import needs
from tests.dsl import backends, probe, serial, stubs

with needs.modules(probe.jax):
    from faran import Ilqr, IlqrLineSearch, IlqrRegularization
    from faran.types import JaxState, JaxControlInputSequence

    import jax.numpy as jnp


def planner_tracking_a_cart_position(
    *,
    create_ilqr,
    create_costs,
    create_extract,
    create_trajectory,
    types,
    serial,
    horizon: int,
    iterations: int = 1,
    regularization: "IlqrRegularization | None" = None,
    line_search: "IlqrLineSearch | None" = None,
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
        iterations=iterations,
        regularization=regularization,
        line_search=line_search,
    )


class test_that_the_optimum_is_reached_in_one_iteration_when_dynamics_are_linear_and_costs_are_quadratic:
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
                    iterations=2,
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
        numpy=[],
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
        ),
    )
    def test[InputSequenceT: JaxControlInputSequence](
        self,
        planner: "Ilqr[JaxState, InputSequenceT]",
        nominal_input: InputSequenceT,
        initial_state: "JaxState",
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)
        nominal_cost, first_cost, second_cost = np.asarray(control.debug.costs).sum(
            axis=1
        )

        assert first_cost < nominal_cost
        assert second_cost == approx(first_cost, rel=1e-6)


class test_that_the_nominal_input_is_kept_when_the_line_search_rejects_every_step_size:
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
                    line_search=stubs.IlqrLineSearch.rejecting(step_sizes=[1.0, 0.1]),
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
        numpy=[],
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
        ),
    )
    def test[InputSequenceT: JaxControlInputSequence](
        self,
        planner: "Ilqr[JaxState, InputSequenceT]",
        nominal_input: InputSequenceT,
        initial_state: "JaxState",
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_nominal_input_is_kept_when_the_regularization_is_large:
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
                    regularization=stubs.IlqrRegularization.exceeded_at(1e12),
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
        numpy=[],
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
        ),
    )
    def test[InputSequenceT: JaxControlInputSequence](
        self,
        planner: "Ilqr[JaxState, InputSequenceT]",
        nominal_input: InputSequenceT,
        initial_state: "JaxState",
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, nominal_input)


class test_that_the_parallel_line_search_selects_the_step_size_with_the_largest_cost_reduction:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=[1.0, 0.5, 0.25]
                ),
                actual_reductions := [1.0, 3.0, 2.0],
                expected_reductions := [4.0, 3.0, 2.0],
                expected_index := 1,
            ),
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=[1.0, 0.5, 0.25]
                ),
                actual_reductions := [np.nan, 0.5, 0.2],
                expected_reductions := [4.0, 3.0, 2.0],
                expected_index := 1,
            ),
        ]

    @backends.parametrize(
        ["line_search", "actual_reductions", "expected_reductions", "expected_index"],
        numpy=[],
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(
        self,
        line_search: "IlqrLineSearch",
        actual_reductions: Sequence[float],
        expected_reductions: Sequence[float],
        expected_index: int,
    ) -> None:
        selection = line_search.select(
            actual_reductions=jnp.asarray(actual_reductions),
            expected_reductions=jnp.asarray(expected_reductions),
        )

        assert selection.index == expected_index
        assert selection.accepted


class test_that_the_parallel_line_search_rejects_every_step_size_when_no_rollout_reduces_the_cost:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=[1.0, 0.5, 0.25]
                ),
                actual_reductions := [-1.0, -0.5, -0.2],
                expected_reductions := [4.0, 3.0, 2.0],
            ),
            (
                line_search := create_ilqr.line_search.parallel(
                    step_sizes=[1.0, 0.5, 0.25]
                ),
                actual_reductions := [np.nan, np.nan, np.nan],
                expected_reductions := [4.0, 3.0, 2.0],
            ),
        ]

    @backends.parametrize(
        ["line_search", "actual_reductions", "expected_reductions"],
        numpy=[],
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(
        self,
        line_search: "IlqrLineSearch",
        actual_reductions: Sequence[float],
        expected_reductions: Sequence[float],
    ) -> None:
        selection = line_search.select(
            actual_reductions=jnp.asarray(actual_reductions),
            expected_reductions=jnp.asarray(expected_reductions),
        )

        assert not selection.accepted


class test_that_the_first_increase_sets_the_adaptive_regularization_to_the_minimum:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    minimum=(minimum := 0.01), maximum=100.0, factor=2.0
                ),
                minimum,
            ),
        ]

    @backends.parametrize(
        ["regularization", "minimum"],
        numpy=[],
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(self, regularization: "IlqrRegularization", minimum: float) -> None:
        assert regularization.value == 0.0
        assert regularization.increased().value == approx(minimum)


class test_that_a_decrease_below_the_minimum_sets_the_adaptive_regularization_to_zero:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    minimum=0.01, maximum=100.0, factor=2.0
                ),
            ),
        ]

    @backends.parametrize(
        ["regularization"],
        numpy=[],
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(self, regularization: "IlqrRegularization") -> None:
        assert regularization.increased().decreased().value == 0.0


class test_that_the_adaptive_regularization_exceeds_the_maximum_after_repeated_increases:
    @staticmethod
    def cases(create_ilqr) -> Sequence[tuple]:
        return [
            (
                regularization := create_ilqr.regularization.adaptive(
                    minimum=0.01, maximum=100.0, factor=2.0
                ),
                increase_count := 10,
            ),
        ]

    @backends.parametrize(
        ["regularization", "increase_count"],
        numpy=[],
        jax=lambda cases=cases: cases(create_ilqr=create_ilqr.jax),
    )
    def test(self, regularization: "IlqrRegularization", increase_count: int) -> None:
        increased = regularization.increased()

        assert not increased.exceeded

        for _ in range(increase_count):
            increased = increased.increased()

        assert increased.exceeded
