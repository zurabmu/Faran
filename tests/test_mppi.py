from typing import Callable, Sequence, SupportsFloat
from functools import partial

from faran import (
    State,
    StateSequence,
    StateBatch,
    ControlInputBatch,
    Mppi,
    DynamicalModel,
    ControlInputSequence,
    PlanarPoint,
    PlanarPose,
    costs as create_costs,
    extract,
    trajectory,
    mppi as create_mppi,
    model as create_model,
    update,
    padding,
    sampler,
    types,
    temperature,
)

import numpy as np
from numtypes import array

from tests.dsl import mppi as data, costs, serial, stubs
from tests.dsl import backends


class test_that_mppi_favors_samples_with_lower_costs:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    # Low temperature, optimal should be close to best.
                    temperature=temperature.constant(0.1),
                    model=stubs.DynamicalModel.returns(
                        rollouts=data.state_batch(  # Doesn't matter for this test case.
                            np.random.uniform(
                                low=0.0, high=1.0, size=(T := 4, D_x := 2, M := 3)
                            )
                        ),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array(
                                        [
                                            # Medium energy sample.
                                            np.random.uniform(
                                                low=-6.0, high=-5.0, size=(T, D_u := 3)
                                            ),
                                            # Spends the least energy, should be favored.
                                            optimal_control := (
                                                np.random.uniform(
                                                    low=-1.0, high=1.0, size=(T, D_u)
                                                )
                                            ),
                                            # High energy sample.
                                            np.random.uniform(
                                                low=10.0, high=11.0, size=(T, D_u)
                                            ),
                                        ]
                                    )
                                    .transpose(1, 2, 0)
                                    .tolist(),
                                    shape=(T, D_u, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([1.0, 2.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                np.random.uniform(low=-1.0, high=1.0, size=(T, D_u))
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
                expected_optimal_control := data.control_input_sequence(
                    optimal_control
                ),
                # Allow some tolerance, since temp. is not that small.
                tolerance := 1e-3,
            ),
        ]

    @backends.parametrize(
        [
            "mppi",
            "nominal_input",
            "initial_state",
            "expected_optimal_control",
            "tolerance",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        expected_optimal_control: ControlInputSequenceT,
        tolerance: float,
    ) -> None:
        control = mppi.step(nominal_input=nominal_input, initial_state=initial_state)

        assert np.allclose(control.optimal, expected_optimal_control, atol=tolerance)


class test_that_mppi_shifts_control_sequence_left_when_replanning:
    @staticmethod
    def cases(
        create_mppi, temperature, update, padding, data, costs
    ) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    planning_interval=3,
                    update_function=update.none(),
                    padding_function=padding.zero(),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(
                            np.zeros((T := 5, D_x := 1, M := 5))
                        ),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                np.random.uniform(
                                    low=-1.0, high=1.0, size=(T, D_u := 2, M)
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                array(
                                    [
                                        [1.0, 2.0],
                                        [3.0, 4.0],
                                        [5.0, 6.0],
                                        [7.0, 8.0],
                                        [9.0, 10.0],
                                    ],
                                    shape=(T, D_u),
                                )
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
                # After one step, nominal control should be shifted left and padded with zeros.
                expected_nominal_control := data.control_input_sequence(
                    array(
                        [
                            [7.0, 8.0],
                            [9.0, 10.0],
                            [0.0, 0.0],
                            [0.0, 0.0],
                            [0.0, 0.0],
                        ],
                        shape=(T, D_u),
                    )
                ),
            ),
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state", "expected_nominal_control"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            update=update.numpy,
            padding=padding.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            update=update.jax,
            padding=padding.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        expected_nominal_control: ControlInputSequenceT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.allclose(control.nominal, expected_nominal_control)


class test_that_mppi_uses_samples_with_higher_costs_when_temperature_is_high:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    # High temperature, should use all samples equally.
                    temperature=temperature.constant(3e3),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(
                            np.zeros((T := 2, D_x := 1, M := 3))
                        ),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array(
                                        [
                                            # High cost sample
                                            control_1 := [[10.0, 10.0], [10.0, 10.0]],
                                            # Low cost sample
                                            control_2 := [[1.0, 1.0], [1.0, 1.0]],
                                            # Medium cost sample
                                            control_3 := [[5.0, 5.0], [5.0, 5.0]],
                                        ],
                                    )
                                    .transpose(1, 2, 0)
                                    .tolist(),
                                    shape=(T, D_u := 2, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                array([[0.0, 0.0], [0.0, 0.0]], shape=(T, D_u))
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
                # Result should be close to average of all controls.
                expected_optimal_control := data.control_input_sequence(
                    array(
                        np.mean([control_1, control_2, control_3], axis=0),
                        shape=(T, D_u),
                    )
                ),
            )
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state", "expected_optimal_control"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        expected_optimal_control: ControlInputSequenceT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.allclose(control.optimal, expected_optimal_control, rtol=0.1)


class test_that_a_changed_temperature_is_used_in_the_next_step:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                temperature_provider := stubs.TemperatureProvider.returns(
                    data.temperature(0.1)
                ),
                changed_temperature := data.temperature(high_temperature := 3e3),
                mppi := create_mppi.base(
                    temperature=temperature_provider,
                    model=(
                        model := stubs.DynamicalModel.returns(
                            data.state_batch(np.zeros((T := 2, D_x := 1, M := 3))),
                            when_control_inputs_are=(
                                sampled_inputs := data.control_input_batch(
                                    array(
                                        np.array(
                                            [
                                                [[10.0, 10.0], [10.0, 10.0]],
                                                [[1.0, 1.0], [1.0, 1.0]],
                                                [[5.0, 5.0], [5.0, 5.0]],
                                            ]
                                        )
                                        .transpose(1, 2, 0)
                                        .tolist(),
                                        shape=(T, D_u := 2, M),
                                    )
                                )
                            ),
                            and_initial_state_is=(
                                initial_state := data.state(array([0.0], shape=(D_x,)))
                            ),
                        )
                    ),
                    cost_function=costs.energy(),
                    sampler=(
                        sampler := stubs.Sampler.returns(
                            sampled_inputs,
                            when_nominal_input_is=(
                                nominal_input := data.control_input_sequence(
                                    np.zeros((T, D_u))
                                )
                            ),
                        )
                    ),
                ),
                mppi_with_high_temperature := create_mppi.base(
                    temperature=temperature.constant(high_temperature),
                    model=model,
                    cost_function=costs.energy(),
                    sampler=sampler,
                ),
                nominal_input,
                initial_state,
            )
        ]

    @backends.parametrize(
        [
            "temperature_provider",
            "changed_temperature",
            "mppi",
            "mppi_with_high_temperature",
            "nominal_input",
            "initial_state",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[
        StateT: State,
        ControlInputSequenceT: ControlInputSequence,
        TemperatureT: SupportsFloat,
    ](
        self,
        temperature_provider: stubs.TemperatureProvider[TemperatureT],
        changed_temperature: TemperatureT,
        mppi: Mppi[StateT, ControlInputSequenceT],
        mppi_with_high_temperature: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
    ) -> None:
        before = mppi.step(nominal_input=nominal_input, initial_state=initial_state)
        temperature_provider.change_to(changed_temperature)
        after = mppi.step(nominal_input=nominal_input, initial_state=initial_state)

        assert not np.allclose(after.optimal, before.optimal)
        assert np.allclose(
            after.optimal,
            mppi_with_high_temperature.step(
                nominal_input=nominal_input, initial_state=initial_state
            ).optimal,
        )


class test_that_mppi_optimal_control_is_convex_combination_of_samples:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                # If the weights sum to 1, then the optimal control should be a convex combination
                # of the samples, meaning it must be within the convex hull of the samples.
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(
                            np.zeros((T := 2, D_x := 1, M := 2))
                        ),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array(
                                        [[[3.0], [3.0]], [[-3.0], [-3.0]]],
                                    )
                                    .transpose(1, 2, 0)
                                    .tolist(),
                                    shape=(T, D_u := 1, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                array([[0.0], [0.0]], shape=(T, D_u))
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
                sampled_inputs,
            )
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state", "sampled_inputs"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        sampled_inputs: ControlInputBatch,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        samples_array = np.asarray(sampled_inputs)
        optimal_array = np.asarray(control.optimal)

        sample_min = np.min(samples_array, axis=2)
        sample_max = np.max(samples_array, axis=2)

        assert np.all(optimal_array >= sample_min - 1e-6)
        assert np.all(optimal_array <= sample_max + 1e-6)


class test_that_mppi_converges_to_target_state:
    @staticmethod
    def cases(
        create_mppi, temperature, create_model, data, costs, sampler, types
    ) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    model=(
                        model := create_model.integrator.dynamical(
                            time=types.time(step_size=0.1)
                        )
                    ),
                    cost_function=costs.quadratic_distance_to_origin(),
                    sampler=sampler.gaussian(
                        standard_deviation=array([5.0, 5.0], shape=(D_u := 2,)),
                        rollout_count=200,
                        to_batch=data.control_input_batch,
                        seed=42,
                    ),
                ),
                model,
                current_state := data.state(array([224.0, 52.0], shape=(D_x := 2,))),
                nominal_input := data.control_input_sequence(np.zeros((T := 10, D_u))),
                max_iterations := 100,
                convergence_threshold := 0.1,
            ),
        ]

    @backends.parametrize(
        [
            "mppi",
            "model",
            "current_state",
            "nominal_input",
            "max_iterations",
            "convergence_threshold",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            create_model=create_model.numpy,
            data=data.numpy,
            costs=costs.numpy,
            sampler=sampler.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            create_model=create_model.jax,
            data=data.jax,
            costs=costs.jax,
            sampler=sampler.jax,
            types=types.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        model: DynamicalModel[
            StateT, StateSequence, StateBatch, ControlInputSequenceT, ControlInputBatch
        ],
        current_state: StateT,
        nominal_input: ControlInputSequenceT,
        max_iterations: int,
        convergence_threshold: float,
    ) -> None:
        for _ in range(max_iterations):
            control = mppi.step(
                nominal_input=nominal_input, initial_state=current_state
            )
            nominal_input = control.nominal

            if (
                np.linalg.norm(
                    current_state := model.step(control.optimal, current_state)
                )
                < convergence_threshold
            ):
                break

        assert (
            final_distance := np.linalg.norm(current_state)
        ) < convergence_threshold, (
            f"MPPI did not converge to origin. "
            f"Final distance: {final_distance:.4f}, threshold: {convergence_threshold}"
        )


class test_that_mppi_does_not_overflow_when_sample_cost_differences_are_very_large:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1e-10),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(
                            np.zeros((T := 2, D_x := 1, M := 3))
                        ),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array(
                                        [
                                            sample_1 := [[1e-5], [1e-5]],
                                            sample_2 := [[2.0], [2.0]],
                                            sample_3 := [[3e10], [3e10]],
                                        ]
                                    )
                                    .transpose(1, 2, 0)
                                    .tolist(),
                                    shape=(T, D_u := 1, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                np.zeros((T, D_u))
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
            ),
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.all(np.isfinite(control.optimal)), (
            f"Optimal control contains non-finite values: {control.optimal}"
        )


class test_that_mppi_does_not_underflow_when_sample_cost_differences_are_very_small:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(
                            np.zeros((T := 2, D_x := 1, M := 3))
                        ),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array(
                                        [
                                            sample_1 := [[1.0], [1.0]],
                                            sample_2 := [[1.0], [1.0]],
                                            sample_3 := [[1.0], [1.0]],
                                        ]
                                    )
                                    .transpose(1, 2, 0)
                                    .tolist(),
                                    shape=(T, D_u := 1, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                np.zeros((T, D_u))
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
            ),
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.all(np.isfinite(control.optimal)), (
            f"Optimal control contains non-finite values: {control.optimal}"
        )
        assert not np.allclose(control.optimal, 0.0), (
            f"Optimal control is unexpectedly zero: {control.optimal}"
        )


class test_that_mppi_uses_update_function_to_update_nominal_input:
    @staticmethod
    def cases(create_mppi, temperature, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    update_function=stubs.UpdateFunction.returns(
                        data.control_input_sequence(
                            array([[9.0, 9.0], [10.0, 10.0]], shape=(T := 2, D_u := 2))
                        ),
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                array([[2.0, 3.0], [1.0, 2.0]], shape=(T, D_u))
                            )
                        ),
                        and_optimal_input_is=data.control_input_sequence(
                            array(sample := [[1.0, 2.0], [3.0, 4.0]], shape=(T, D_u))
                        ),
                    ),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(np.zeros((T, D_x := 1, M := 1))),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array([sample]).transpose(1, 2, 0).tolist(),
                                    shape=(T, D_u, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs, when_nominal_input_is=nominal_input
                    ),
                ),
                nominal_input,
                initial_state,
                # Should also be shifted
                expected_updated_input := data.control_input_sequence(
                    array([[10.0, 10.0], [0.0, 0.0]], shape=(T, D_u))
                ),
            ),
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state", "expected_updated_input"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        expected_updated_input: ControlInputSequenceT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.allclose(control.nominal, expected_updated_input), (
            f"Expected nominal input to be updated to {expected_updated_input}, "
            f"but got {control.nominal} instead."
        )


class test_that_mppi_uses_padding_function_to_pad_nominal_input:
    @staticmethod
    def cases(create_mppi, temperature, update, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    planning_interval=(padding_size := 2),
                    update_function=update.none(),
                    padding_function=stubs.PaddingFunction.returns(
                        data.control_input_sequence(
                            array(
                                [[12.0, 16.0], [17.0, 18.0]],
                                shape=(padding_size, D_u := 2),
                            )
                        ),
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                array(
                                    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
                                    shape=(T := 4, D_u),
                                )
                            )
                        ),
                        and_padding_size_is=padding_size,
                    ),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(np.zeros((T, D_x := 1, M := 3))),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                np.random.uniform(low=-1.0, high=1.0, size=(T, D_u, M))  # type: ignore
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(  # type: ignore
                        sampled_inputs, when_nominal_input_is=nominal_input
                    ),
                ),
                nominal_input,
                initial_state,
                expected_nominal_control := data.control_input_sequence(
                    array(
                        [[5.0, 6.0], [7.0, 8.0], [12.0, 16.0], [17.0, 18.0]],
                        shape=(T, D_u),
                    )
                ),
            ),
        ]

    @backends.parametrize(
        ["mppi", "nominal_input", "initial_state", "expected_nominal_control"],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            update=update.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            update=update.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        expected_nominal_control: ControlInputSequenceT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.allclose(control.nominal, expected_nominal_control), (
            f"Expected nominal input to be padded with custom values, "
            f"but got {control.nominal} instead of {expected_nominal_control}."
        )


class test_that_mppi_uses_filter_function_to_filter_optimal_control:
    @staticmethod
    def cases(create_mppi, temperature, update, data, costs) -> Sequence[tuple]:
        return [
            (
                mppi := create_mppi.base(
                    temperature=temperature.constant(1.0),
                    update_function=update.use_optimal_control(),
                    filter_function=stubs.FilterFunction.returns(
                        expected_optimal_control := data.control_input_sequence(
                            array(
                                [[10.0, 20.0], [30.0, 40.0]],
                                shape=(T := 2, D_u := 2),
                            )
                        ),
                        when_optimal_input_is=data.control_input_sequence(
                            array(sample := [[1.0, 2.0], [3.0, 4.0]], shape=(T, D_u))
                        ),
                    ),
                    model=stubs.DynamicalModel.returns(
                        rollouts := data.state_batch(np.zeros((T, D_x := 1, M := 1))),
                        when_control_inputs_are=(
                            sampled_inputs := data.control_input_batch(
                                array(
                                    np.array([sample]).transpose(1, 2, 0).tolist(),
                                    shape=(T, D_u, M),
                                )
                            )
                        ),
                        and_initial_state_is=(
                            initial_state := data.state(array([0.0], shape=(D_x,)))
                        ),
                    ),
                    cost_function=costs.energy(),
                    sampler=stubs.Sampler.returns(
                        sampled_inputs,
                        when_nominal_input_is=(
                            nominal_input := data.control_input_sequence(
                                array([[0.0, 0.0], [0.0, 0.0]], shape=(T, D_u))
                            )
                        ),
                    ),
                ),
                nominal_input,
                initial_state,
                expected_optimal_control,
                # Since we are directly updating to the optimal control, nominal should be shifted optimal control.
                expected_nominal_control := data.control_input_sequence(
                    array([[30.0, 40.0], [0.0, 0.0]], shape=(T, D_u))
                ),
            ),
        ]

    @backends.parametrize(
        [
            "mppi",
            "nominal_input",
            "initial_state",
            "expected_optimal_control",
            "expected_nominal_control",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            update=update.numpy,
            data=data.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            update=update.jax,
            data=data.jax,
            costs=costs.jax,
        ),
    )
    def test[StateT: State, ControlInputSequenceT: ControlInputSequence](
        self,
        mppi: Mppi[StateT, ControlInputSequenceT],
        nominal_input: ControlInputSequenceT,
        initial_state: StateT,
        expected_optimal_control: ControlInputSequenceT,
        expected_nominal_control: ControlInputSequenceT,
    ) -> None:
        control = mppi.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert np.allclose(control.optimal, expected_optimal_control), (
            f"Expected optimal control to be filtered, "
            f"but got {control.optimal} instead of {expected_optimal_control}."
        )
        assert np.allclose(control.nominal, expected_nominal_control), (
            f"Expected nominal control to be {expected_nominal_control}, "
            f"but got {control.nominal} instead."
        )


class test_that_mppi_does_not_reuse_provided_values:
    @staticmethod
    def cases(
        create_mppi,
        temperature,
        create_costs,
        create_serial,
        extract,
        trajectory,
        serial,
        serial_types,
        data,
        types,
    ) -> Sequence[tuple]:
        time = types.time(step_size=0.05)
        horizon = 10

        def zero_input():
            return serial_types.control_input_sequence.create(
                efforts=np.zeros((horizon, 2))
            )

        def random_samples(*, scale: float):
            rng = np.random.default_rng(seed=0)

            return data.control_input_batch(
                rng.normal(scale=scale, size=(horizon, 2, 16))
            )

        def tracking_planner(reference):
            arm = serial.chain_on_fixed_mount(
                links=serial.triple_pendulum_links()[:2],
                gravity=9.81,
                time=time,
                substep_count=1,
            )

            return create_mppi.base(
                model=arm,
                cost_function=create_costs.tracking.planar_pose(
                    reference=reference,
                    # The tip of the second link
                    frame=extract.serial.frame(
                        arm, link=2, point=PlanarPoint.of(x=0.5, y=0.0)
                    ),
                    time=time,
                    position_weights={"along": 1.0, "across": 1.0},
                ),
                sampler=stubs.Sampler.returns(
                    random_samples(scale=5.0), when_nominal_input_is=zero_input()
                ),
                temperature=temperature.constant(1.0),
            )

        def cart_planner(tip_wrench):
            return serial.planner(
                serial.lower_body(
                    links=serial.triple_pendulum_links()[:1],
                    cart_mass=3.0,
                    tip_wrench=tip_wrench,
                    tip_point=serial_types.point.of(x=0.6),
                    gravity=9.81,
                    time=time,
                    substep_count=5,
                ),
                samples=random_samples(scale=5.0),
                nominal_input=zero_input(),
            )

        def moving_mount_planner(mount_motion):
            return serial.planner(
                serial.upper_body(
                    links=serial.triple_pendulum_links()[1:],
                    mount_motion=mount_motion,
                    gravity=9.81,
                    time=time,
                    substep_count=5,
                ),
                samples=random_samples(scale=0.05),
                nominal_input=zero_input(),
            )

        return [
            (
                planner := tracking_planner(
                    reference := create_costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=0.8, y=0.0, angle=0.0)
                        ).query(np.zeros(horizon))
                    )
                ),
                change_provider := partial(
                    reference.replace,
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.0, y=0.8, angle=0.0)
                    ).query(np.zeros(horizon)),
                ),
                new_planner := tracking_planner(reference),
                initial_state := serial_types.state.create(
                    positions=np.array([0.3, 0.4]), velocities=np.zeros(2)
                ),
                nominal_input := zero_input(),
                optimal_input := serial.optimal_input,
            ),
            (
                planner := tracking_planner(
                    reference := create_costs.tracking.reference.following(
                        trajectory.planar.pose.circle(
                            center=PlanarPoint.of(x=0.5, y=0.3), radius=0.4, period=2.0
                        ),
                        horizon=horizon,
                        time=time,
                    )
                ),
                change_provider := partial(reference.start_at, step=20),
                new_planner := tracking_planner(reference),
                initial_state := serial_types.state.create(
                    positions=np.array([0.3, 0.4]), velocities=np.zeros(2)
                ),
                nominal_input := zero_input(),
                optimal_input := serial.optimal_input,
            ),
            (
                planner := cart_planner(
                    tip_wrench := create_serial.tip.wrench.external(
                        serial_types.wrench_sequence.constant(horizon=horizon)
                    )
                ),
                change_provider := partial(
                    tip_wrench.replace,
                    serial_types.wrench_sequence.constant(
                        horizon=horizon,
                        wrench=serial_types.wrench.of(
                            force_x=5.0, force_y=-40.0, moment=2.0
                        ),
                    ),
                ),
                new_planner := cart_planner(tip_wrench),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 0.5]), velocities=np.zeros(2)
                ),
                nominal_input := zero_input(),
                optimal_input := serial.optimal_input,
            ),
            (
                planner := moving_mount_planner(
                    mount_motion := create_serial.mount.motion.external(
                        serial.resting_motion(horizon=horizon)
                    )
                ),
                change_provider := partial(
                    mount_motion.replace,
                    serial_types.motion.create(
                        pose=serial_types.pose.of(x=0.3, y=0.6, angle=0.4),
                        velocity=serial_types.velocity.of(x=0.2, angular=-0.5),
                        accelerations=serial_types.acceleration_sequence.create(
                            x=np.full(horizon, 4.0),
                            y=np.full(horizon, -2.0),
                            angular=np.full(horizon, 3.0),
                        ),
                    ),
                ),
                new_planner := moving_mount_planner(mount_motion),
                initial_state := serial_types.state.create(
                    positions=np.array([-1.0, 0.5]), velocities=np.zeros(2)
                ),
                nominal_input := zero_input(),
                optimal_input := serial.optimal_input,
            ),
            (
                planner := moving_mount_planner(
                    mount_motion := create_serial.mount.motion.following(
                        trajectory.planar.pose.circle(
                            center=PlanarPoint.of(x=0.5, y=0.3), radius=0.4, period=2.0
                        ),
                        horizon=horizon,
                        time=time,
                    )
                ),
                change_provider := partial(mount_motion.start_at, step=20),
                new_planner := moving_mount_planner(mount_motion),
                initial_state := serial_types.state.create(
                    positions=np.array([-1.0, 0.5]), velocities=np.zeros(2)
                ),
                nominal_input := zero_input(),
                optimal_input := serial.optimal_input,
            ),
        ]

    @backends.parametrize(
        [
            "planner",
            "change_provider",
            "new_planner",
            "initial_state",
            "nominal_input",
            "optimal_input",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            temperature=temperature.numpy,
            create_costs=create_costs.numpy,
            create_serial=create_model.numpy.serial,
            extract=extract.numpy,
            trajectory=trajectory.numpy,
            serial=serial.numpy,
            serial_types=types.numpy.serial,
            data=data.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            temperature=temperature.jax,
            create_costs=create_costs.jax,
            create_serial=create_model.jax.serial,
            extract=extract.jax,
            trajectory=trajectory.jax,
            serial=serial.jax,
            serial_types=types.jax.serial,
            data=data.jax,
            types=types.jax,
        ),
    )
    def test[StateT, InputSequenceT](
        self,
        planner: Mppi[StateT, InputSequenceT],
        change_provider: Callable[[], None],
        new_planner: Mppi[StateT, InputSequenceT],
        initial_state: StateT,
        nominal_input: InputSequenceT,
        optimal_input: serial.OptimalInput[StateT, InputSequenceT],
    ) -> None:
        before = optimal_input(
            planner, nominal_input=nominal_input, initial_state=initial_state
        )
        change_provider()
        after = optimal_input(
            planner, nominal_input=nominal_input, initial_state=initial_state
        )

        assert not np.allclose(after, before)
        assert np.allclose(
            after,
            optimal_input(
                new_planner, nominal_input=nominal_input, initial_state=initial_state
            ),
        )
