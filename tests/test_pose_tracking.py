from typing import Sequence

from faran import (
    Costs,
    CostFunction,
    Mppi,
    PlanarPoint,
    PlanarPose,
    StoredPoseReference,
    costs,
    extract,
    model as create_model,
    mppi as create_mppi,
    sampler,
    trajectory,
    types,
)

from numtypes import Array

import numpy as np
from pytest import approx, mark

from tests.dsl import mppi as data, costs as test_costs, backends, serial, stubs


class test_that_pose_tracking_cost_is_zero_when_frame_follows_reference:
    @staticmethod
    def cases(data, costs, types, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.stored(
                        data.planar_pose_reference(
                            poses=np.array(
                                [[0.0, 1.0, 0.2], [0.5, 1.0, 0.3], [1.5, 1.0, 0.5]]
                            ),
                            velocities=np.array(
                                [[1.0, 0.0, 0.2], [2.0, 0.0, 0.4], [4.0, 0.0, 0.8]]
                            ),
                            # The change of the velocities over each time step
                            accelerations=np.array(
                                [[9.0, 9.0, 9.0], [2.0, 0.0, 0.4], [4.0, 0.0, 0.8]]
                            ),
                        )
                    ),
                    frame=test_costs.frame_of_states(),
                    time_step_size=0.5,
                    position_weights=(1.0, 2.0),
                    angle_weight=3.0,
                    velocity_weights=(4.0, 5.0, 6.0),
                    acceleration_weights=(7.0, 8.0, 9.0),
                ),
                inputs := data.control_input_batch(np.zeros((3, 1, 1))),
                states := data.state_batch(
                    np.array(
                        [
                            [0.0, 1.0, 0.2, 1.0, 0.0, 0.2],
                            [0.5, 1.0, 0.3, 2.0, 0.0, 0.4],
                            [1.5, 1.0, 0.5, 4.0, 0.0, 0.8],
                        ]
                    )[..., None]
                ),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states"],
        numpy=cases(
            data=data.numpy,
            costs=costs.numpy,
            types=types.numpy,
            test_costs=test_costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax, costs=costs.jax, types=types.jax, test_costs=test_costs.jax
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
    ) -> None:
        assert np.allclose(np.asarray(cost(inputs=inputs, states=states)), 0.0)


class test_that_position_error_is_weighted_along_and_across_reference_pose:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        def cost(*, position_weights: tuple[float, float]):
            return costs.tracking.pose(
                reference=costs.tracking.reference.stored(
                    # Facing along the y axis
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.0, y=0.0, angle=np.pi / 2)
                    ).query(np.zeros(1))
                ),
                frame=test_costs.frame_of_states(),
                time_step_size=0.1,
                position_weights=position_weights,
            )

        return [
            (
                cost(position_weights=(along := 1.0, across := 0.0)),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states := data.state_batch(
                    np.array(
                        [
                            # 2 m across and 3 m along the reference pose
                            [[2.0, 0.0], [0.0, 3.0], [np.pi / 2] * 2, *[[0.0] * 2] * 3]
                        ]
                    )
                ),
                expected := np.array([[0.0, 9.0]]),
            ),
            (
                cost(position_weights=(along := 0.0, across := 4.0)),
                inputs,
                states,
                expected := np.array([[16.0, 0.0]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "expected"],
        numpy=cases(
            data=data.numpy,
            costs=costs.numpy,
            trajectory=trajectory.numpy,
            test_costs=test_costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            costs=costs.jax,
            trajectory=trajectory.jax,
            test_costs=test_costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        expected: Array,
    ) -> None:
        assert np.allclose(np.asarray(cost(inputs=inputs, states=states)), expected)


class test_that_angle_error_is_measured_across_half_turn:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.stored(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=0.0, y=0.0, angle=np.pi - 0.1)
                        ).query(np.zeros(1))
                    ),
                    frame=test_costs.frame_of_states(),
                    time_step_size=0.1,
                    angle_weight=1.0,
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states := data.state_batch(
                    np.array(
                        [
                            [
                                [0.0, 0.0],
                                [0.0, 0.0],
                                # Both angles are 0.2 rad from the reference
                                [-np.pi + 0.1, np.pi - 0.3],
                                *[[0.0] * 2] * 3,
                            ]
                        ]
                    )
                ),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states"],
        numpy=cases(
            data=data.numpy,
            costs=costs.numpy,
            trajectory=trajectory.numpy,
            test_costs=test_costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            costs=costs.jax,
            trajectory=trajectory.jax,
            test_costs=test_costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
    ) -> None:
        across_half_turn, within_half_turn = np.asarray(
            cost(inputs=inputs, states=states)
        )[0]

        assert across_half_turn == approx(within_half_turn, rel=1e-4)


class test_that_only_distance_beyond_tolerance_is_penalized:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.stored(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=1.0, y=1.0, angle=0.0)
                        ).query(np.zeros(1))
                    ),
                    frame=test_costs.frame_of_states(),
                    time_step_size=0.1,
                    position_weights=(2.0, 2.0),
                    tolerance=0.1,
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states := data.state_batch(
                    np.array(
                        [
                            [
                                # 0.05 m and 0.3 m from the reference
                                [1.0, 1.0],
                                [1.05, 1.3],
                                *[[0.0] * 2] * 4,
                            ]
                        ]
                    )
                ),
                # 2 * (0.3 - 0.1)²
                expected := np.array([[0.0, 0.08]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "expected"],
        numpy=cases(
            data=data.numpy,
            costs=costs.numpy,
            trajectory=trajectory.numpy,
            test_costs=test_costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            costs=costs.jax,
            trajectory=trajectory.jax,
            test_costs=test_costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        expected: Array,
    ) -> None:
        assert np.allclose(np.asarray(cost(inputs=inputs, states=states)), expected)


class test_that_velocity_and_acceleration_errors_are_weighted_per_component:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        def cost(
            *,
            velocity_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
            acceleration_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ):
            return costs.tracking.pose(
                # At rest at the origin
                reference=costs.tracking.reference.stored(
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.0, y=0.0, angle=0.0)
                    ).query(np.zeros(3))
                ),
                frame=test_costs.frame_of_states(),
                time_step_size=0.5,
                velocity_weights=velocity_weights,
                acceleration_weights=acceleration_weights,
            )

        return [
            (
                cost(velocity_weights=(1.0, 10.0, 100.0)),
                inputs := data.control_input_batch(np.zeros((3, 1, 1))),
                states := data.state_batch(
                    np.array(
                        [
                            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
                            [0.0, 0.0, 0.0, 3.0, 2.0, 1.0],
                        ]
                    )[..., None]
                ),
                expected := np.array(
                    [[1 * 0 + 10 * 1 + 100 * 0], [1 + 40 + 900], [9 + 40 + 100]]
                ),
            ),
            (
                cost(acceleration_weights=(1.0, 10.0, 100.0)),
                inputs,
                states,
                # The velocity changes by (1, 1, 3) and then by (2, 0, -2) in 0.5 s, and
                # the acceleration of the first time step is not penalized
                expected := np.array([[0.0], [4 + 40 + 3600], [16 + 0 + 1600]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "expected"],
        numpy=cases(
            data=data.numpy,
            costs=costs.numpy,
            trajectory=trajectory.numpy,
            test_costs=test_costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            costs=costs.jax,
            trajectory=trajectory.jax,
            test_costs=test_costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        expected: Array,
    ) -> None:
        assert np.allclose(np.asarray(cost(inputs=inputs, states=states)), expected)


class test_that_most_recently_stored_pose_reference_is_used_in_planner_steps:
    @staticmethod
    def cases(
        create_mppi, costs, extract, trajectory, serial, serial_types, data
    ) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)
        arm = serial.chain_on_fixed_mount(
            links=serial.triple_pendulum_links()[:2],
            gravity=9.81,
            time_step_size=0.05,
            substep_count=1,
        )
        times = 0.05 * np.arange(1, (horizon := 10) + 1)
        samples = data.control_input_batch(rng.normal(scale=5.0, size=(horizon, 2, 16)))
        nominal_input = serial_types.control_input_sequence.create(
            efforts=np.zeros((horizon, 2))
        )

        def planner(reference):
            return create_mppi.base(
                model=arm,
                cost_function=costs.tracking.pose(
                    reference=reference,
                    # The tip of the second link
                    frame=extract.serial.frame(
                        arm, link=2, point=PlanarPoint.of(x=0.5, y=0.0)
                    ),
                    time_step_size=0.05,
                    position_weights=(1.0, 1.0),
                ),
                sampler=stubs.Sampler.returns(
                    samples, when_nominal_input_is=nominal_input
                ),
            )

        return [
            (
                stored := costs.tracking.reference.stored(
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.8, y=0.0, angle=0.0)
                    ).query(times)
                ),
                replacement := trajectory.planar.pose.constant(
                    PlanarPose.of(x=0.0, y=0.8, angle=0.0)
                ).query(times),
                planner_with_stored := planner(stored),
                planner_with_replacement := planner(
                    costs.tracking.reference.stored(replacement)
                ),
                nominal_input,
                initial_state := serial_types.state.create(
                    positions=np.array([0.3, 0.4]), velocities=np.zeros(2)
                ),
                optimal_input := serial.optimal_input,
            ),
        ]

    @backends.parametrize(
        [
            "stored",
            "replacement",
            "planner_with_stored",
            "planner_with_replacement",
            "nominal_input",
            "initial_state",
            "optimal_input",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            costs=costs.numpy,
            extract=extract.numpy,
            trajectory=trajectory.numpy,
            serial=serial.numpy,
            serial_types=types.numpy.serial,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            costs=costs.jax,
            extract=extract.jax,
            trajectory=trajectory.jax,
            serial=serial.jax,
            serial_types=types.jax.serial,
            data=data.jax,
        ),
    )
    def test[ReferenceT, StateT, InputSequenceT](
        self,
        stored: StoredPoseReference[ReferenceT],
        replacement: ReferenceT,
        planner_with_stored: Mppi[StateT, InputSequenceT],
        planner_with_replacement: Mppi[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
        optimal_input: serial.OptimalInput[StateT, InputSequenceT],
    ) -> None:
        before = optimal_input(
            planner_with_stored,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )
        stored.replace(replacement)
        after = optimal_input(
            planner_with_stored,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert not np.allclose(after, before)
        assert np.allclose(
            after,
            optimal_input(
                planner_with_replacement,
                nominal_input=nominal_input,
                initial_state=initial_state,
            ),
        )


@mark.integration
class test_that_planner_makes_tip_of_arm_follow_circle:
    @staticmethod
    def cases(
        create_mppi, create_model, costs, extract, trajectory, sampler, types
    ) -> Sequence[tuple]:
        serial = create_model.serial
        arm = serial.dynamical(
            mount=serial.mount.fixed(),
            links=[
                types.serial.link.create(
                    joint=types.serial.joint.revolute(effort_limits=(-30.0, 30.0)),
                    mass=1.0,
                    center_of_mass=PlanarPoint.of(x=0.25),
                    inertia=0.02,
                ),
                types.serial.link.create(
                    joint=types.serial.joint.revolute(
                        origin=PlanarPose.of(x=0.5), effort_limits=(-15.0, 15.0)
                    ),
                    mass=0.6,
                    center_of_mass=PlanarPoint.of(x=0.2),
                    inertia=0.008,
                ),
            ],
            tip_wrench=serial.tip_wrench.none(),
            gravity=9.81,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time_step_size=(time_step_size := 0.02), substep_count=2
            ),
        )
        reference = costs.tracking.reference.stored(
            (
                circle := trajectory.planar.pose.circle(
                    center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
                )
            ).query(time_step_size * np.arange(1, (horizon := 30) + 1))
        )
        tip = extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0))

        return [
            (
                planner := create_mppi.base(
                    model=arm,
                    cost_function=costs.combined(
                        costs.tracking.pose(
                            reference=reference,
                            frame=tip,
                            time_step_size=time_step_size,
                            position_weights=(2000.0, 2000.0),
                            velocity_weights=(20.0, 20.0, 0.0),
                        ),
                        costs.comfort.control_effort(weights=np.array([0.001, 0.001])),
                    ),
                    sampler=sampler.gaussian(
                        standard_deviation=np.array([1.0, 0.5]),
                        rollout_count=512,
                        to_batch=types.simple.control_input_batch.create,
                        seed=0,
                    ),
                ),
                arm,
                tip,
                circle,
                reference,
                time_step_size,
                initial_state := types.serial.state.create(
                    # The tip starts on the circle, at (0.55, 0.3)
                    positions=np.array([-0.193, 1.616]),
                    velocities=np.zeros(2),
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 2))
                ),
                state_sequence := types.serial.state_sequence.of_states,
            ),
        ]

    @backends.parametrize(
        [
            "planner",
            "arm",
            "tip",
            "circle",
            "reference",
            "time_step_size",
            "initial_state",
            "nominal_input",
            "state_sequence",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            create_model=create_model.numpy,
            costs=costs.numpy,
            extract=extract.numpy,
            trajectory=trajectory.numpy,
            sampler=sampler.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            create_model=create_model.jax,
            costs=costs.jax,
            extract=extract.jax,
            trajectory=trajectory.jax,
            sampler=sampler.jax,
            types=types.jax,
        ),
    )
    def test(
        self,
        planner,
        arm,
        tip,
        circle,
        reference,
        time_step_size: float,
        initial_state,
        nominal_input,
        state_sequence,
    ) -> None:
        state, states = initial_state, []
        horizon_times = time_step_size * np.arange(1, nominal_input.horizon + 1)

        for step in range(400):
            reference.replace(circle.query(step * time_step_size + horizon_times))
            control = planner.step(
                temperature=10.0, nominal_input=nominal_input, initial_state=state
            )
            nominal_input = control.nominal
            state = arm.step(control.optimal, state)
            states.append(state)

        tip_positions = np.asarray(tip.poses(state_sequence(states).batched()))[
            :, :2, 0
        ]
        targets = np.asarray(circle.query(time_step_size * np.arange(1, 401)).poses())[
            :, :2
        ]
        errors = np.linalg.norm(tip_positions - targets, axis=1)

        # The second revolution, in m, on a circle with a radius of 0.15 m
        assert errors[200:].mean() < 0.04
