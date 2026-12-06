from typing import Sequence

from faran import (
    Costs,
    CostFunction,
    Mppi,
    PlanarPoint,
    PlanarPose,
    ExternalPoseReference,
    costs,
    extract,
    mppi as create_mppi,
    trajectory,
    types,
)
from faran.types import PlanarPoseComponentWeights, PlanarPositionErrorWeights

from numtypes import Array

import numpy as np
from pytest import approx

from tests.dsl import mppi as data, costs as test_costs, backends, serial, stubs


class test_that_cost_is_zero_when_frame_follows_reference:
    @staticmethod
    def cases(data, costs, types, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.external(
                        types.planar_pose_reference(
                            poses=data.planar_pose_components(
                                x=(x := np.array([0.0, 0.5, 1.5])),
                                y=(y := np.array([1.0, 1.0, 1.0])),
                                angle=(angle := np.array([0.2, 0.3, 0.5])),
                            ),
                            velocities=data.planar_pose_components(
                                x=(velocity_x := np.array([1.0, 2.0, 4.0])),
                                y=(velocity_y := np.array([0.0, 0.0, 0.0])),
                                angle=(angular_velocity := np.array([0.2, 0.4, 0.8])),
                            ),
                            # The acceleration of the first time step is not penalized
                            accelerations=data.planar_pose_components(
                                x=np.array([9.0, 2.0, 4.0]),
                                y=np.array([9.0, 0.0, 0.0]),
                                angle=np.array([9.0, 0.4, 0.8]),
                            ),
                        )
                    ),
                    frame=stubs.PlanarFrameExtractor.returns(
                        poses=test_costs.frame_poses(
                            x=x[:, None], y=y[:, None], angle=angle[:, None]
                        ),
                        velocities=test_costs.frame_velocities(
                            x=velocity_x[:, None],
                            y=velocity_y[:, None],
                            angular=angular_velocity[:, None],
                        ),
                        when_states_are=(
                            states := data.state_batch(np.zeros((3, 2, 1)))
                        ),
                    ),
                    time_step_size=0.5,
                    position_weights={"along": 1.0, "across": 2.0},
                    angle_weight=3.0,
                    velocity_weights={"x": 4.0, "y": 5.0, "angle": 6.0},
                    acceleration_weights={"x": 7.0, "y": 8.0, "angle": 9.0},
                ),
                inputs := data.control_input_batch(np.zeros((3, 1, 1))),
                states,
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


class test_that_position_error_is_penalized_only_by_cost_terms_with_a_weight:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        def cost(*, position_weights: PlanarPositionErrorWeights, states):
            return costs.tracking.pose(
                reference=costs.tracking.reference.external(
                    # Facing along the y axis
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.0, y=0.0, angle=np.pi / 2)
                    ).query(np.zeros(1))
                ),
                frame=stubs.PlanarFrameExtractor.returns(
                    # Across and along the reference pose
                    poses=test_costs.frame_poses(
                        x=np.array([[2.0, 0.0]]),
                        y=np.array([[0.0, 3.0]]),
                        angle=np.array([[np.pi / 2, np.pi / 2]]),
                    ),
                    velocities=test_costs.frame_velocities(
                        x=np.zeros((1, 2)), y=np.zeros((1, 2)), angular=np.zeros((1, 2))
                    ),
                    when_states_are=states,
                ),
                time_step_size=0.1,
                position_weights=position_weights,
            )

        return [
            (
                cost(
                    position_weights={"along": 1.0},
                    states=(states := data.state_batch(np.zeros((1, 2, 2)))),
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states,
                penalized := np.array([[False, True]]),
            ),
            (
                cost(
                    position_weights={"across": 1.0},
                    states=(states := data.state_batch(np.zeros((1, 2, 2)))),
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states,
                penalized := np.array([[True, False]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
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
        penalized: Array,
    ) -> None:
        is_penalized = ~np.isclose(np.asarray(cost(inputs=inputs, states=states)), 0.0)

        assert np.array_equal(is_penalized, penalized)


class test_that_angle_error_wraps_around_at_half_turn:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=0.0, y=0.0, angle=np.pi - 0.1)
                        ).query(np.zeros(1))
                    ),
                    frame=stubs.PlanarFrameExtractor.returns(
                        poses=test_costs.frame_poses(
                            x=np.zeros((1, 2)),
                            y=np.zeros((1, 2)),
                            # Both angles are 0.2 rad from the reference
                            angle=np.array([[-np.pi + 0.1, np.pi - 0.3]]),
                        ),
                        velocities=test_costs.frame_velocities(
                            x=np.zeros((1, 2)),
                            y=np.zeros((1, 2)),
                            angular=np.zeros((1, 2)),
                        ),
                        when_states_are=(
                            states := data.state_batch(np.zeros((1, 2, 2)))
                        ),
                    ),
                    time_step_size=0.1,
                    angle_weight=1.0,
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states,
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


class test_that_position_error_within_tolerance_is_not_penalized:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=1.0, y=1.0, angle=0.0)
                        ).query(np.zeros(1))
                    ),
                    frame=stubs.PlanarFrameExtractor.returns(
                        # 0.05 m and 0.3 m from the reference
                        poses=test_costs.frame_poses(
                            x=np.array([[1.0, 1.0]]),
                            y=np.array([[1.05, 1.3]]),
                            angle=np.zeros((1, 2)),
                        ),
                        velocities=test_costs.frame_velocities(
                            x=np.zeros((1, 2)),
                            y=np.zeros((1, 2)),
                            angular=np.zeros((1, 2)),
                        ),
                        when_states_are=(
                            states := data.state_batch(np.zeros((1, 2, 2)))
                        ),
                    ),
                    time_step_size=0.1,
                    position_weights={"along": 2.0, "across": 2.0},
                    tolerance=0.1,
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 2))),
                states,
                penalized := np.array([[False, True]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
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
        penalized: Array,
    ) -> None:
        is_penalized = ~np.isclose(np.asarray(cost(inputs=inputs, states=states)), 0.0)

        assert np.array_equal(is_penalized, penalized)


class test_that_position_penalty_increases_from_zero_beyond_tolerance:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        return [
            (
                cost := costs.tracking.pose(
                    reference=costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=1.0, y=1.0, angle=0.0)
                        ).query(np.zeros(1))
                    ),
                    frame=stubs.PlanarFrameExtractor.returns(
                        # 0.1 m, 0.101 m, 0.2 m and 0.3 m from the reference
                        poses=test_costs.frame_poses(
                            x=np.array([[1.0, 1.0, 1.0, 1.0]]),
                            y=np.array([[1.1, 1.101, 1.2, 1.3]]),
                            angle=np.zeros((1, 4)),
                        ),
                        velocities=test_costs.frame_velocities(
                            x=np.zeros((1, 4)),
                            y=np.zeros((1, 4)),
                            angular=np.zeros((1, 4)),
                        ),
                        when_states_are=(
                            states := data.state_batch(np.zeros((1, 2, 4)))
                        ),
                    ),
                    time_step_size=0.1,
                    position_weights={"along": 2.0, "across": 2.0},
                    tolerance=0.1,
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 4))),
                states,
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
        at_tolerance, just_beyond, *further = np.asarray(
            cost(inputs=inputs, states=states)
        )[0]

        assert at_tolerance == approx(0.0)
        assert just_beyond == approx(0.0, abs=1e-4)
        assert at_tolerance < just_beyond < further[0] < further[1]


class test_that_velocity_error_is_penalized_only_by_cost_terms_with_a_weight:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        def cost(*, velocity_weights: PlanarPoseComponentWeights, states):
            return costs.tracking.pose(
                # At rest at the origin
                reference=costs.tracking.reference.external(
                    trajectory.planar.pose.constant(PlanarPose.origin()).query(
                        np.zeros(1)
                    )
                ),
                frame=stubs.PlanarFrameExtractor.returns(
                    poses=test_costs.frame_poses(
                        x=np.zeros((1, 3)), y=np.zeros((1, 3)), angle=np.zeros((1, 3))
                    ),
                    # Each rollout moves in one component: x, y and angle
                    velocities=test_costs.frame_velocities(
                        x=np.array([[1.0, 0.0, 0.0]]),
                        y=np.array([[0.0, 1.0, 0.0]]),
                        angular=np.array([[0.0, 0.0, 1.0]]),
                    ),
                    when_states_are=states,
                ),
                time_step_size=0.5,
                velocity_weights=velocity_weights,
            )

        return [
            (
                cost(
                    velocity_weights={"x": 1.0},
                    states=(states := data.state_batch(np.zeros((1, 2, 3)))),
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 3))),
                states,
                penalized := np.array([[True, False, False]]),
            ),
            (
                cost(
                    velocity_weights={"y": 1.0},
                    states=(states := data.state_batch(np.zeros((1, 2, 3)))),
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 3))),
                states,
                penalized := np.array([[False, True, False]]),
            ),
            (
                cost(
                    velocity_weights={"angle": 1.0},
                    states=(states := data.state_batch(np.zeros((1, 2, 3)))),
                ),
                inputs := data.control_input_batch(np.zeros((1, 1, 3))),
                states,
                penalized := np.array([[False, False, True]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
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
        penalized: Array,
    ) -> None:
        is_penalized = ~np.isclose(np.asarray(cost(inputs=inputs, states=states)), 0.0)

        assert np.array_equal(is_penalized, penalized)


class test_that_acceleration_error_is_penalized_only_by_cost_terms_with_a_weight:
    @staticmethod
    def cases(data, costs, trajectory, test_costs) -> Sequence[tuple]:
        def cost(*, acceleration_weights: PlanarPoseComponentWeights, states):
            return costs.tracking.pose(
                # At rest at the origin
                reference=costs.tracking.reference.external(
                    trajectory.planar.pose.constant(PlanarPose.origin()).query(
                        np.zeros(2)
                    )
                ),
                frame=stubs.PlanarFrameExtractor.returns(
                    poses=test_costs.frame_poses(
                        x=np.zeros((2, 3)), y=np.zeros((2, 3)), angle=np.zeros((2, 3))
                    ),
                    # Each rollout speeds up in one component: x, y and angle
                    velocities=test_costs.frame_velocities(
                        x=np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                        y=np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]),
                        angular=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]),
                    ),
                    when_states_are=states,
                ),
                time_step_size=0.5,
                acceleration_weights=acceleration_weights,
            )

        return [
            (
                cost(
                    acceleration_weights={"x": 1.0},
                    states=(states := data.state_batch(np.zeros((2, 2, 3)))),
                ),
                inputs := data.control_input_batch(np.zeros((2, 1, 3))),
                states,
                # The acceleration of the first time step is not penalized
                penalized := np.array([[False, False, False], [True, False, False]]),
            ),
            (
                cost(
                    acceleration_weights={"y": 1.0},
                    states=(states := data.state_batch(np.zeros((2, 2, 3)))),
                ),
                inputs := data.control_input_batch(np.zeros((2, 1, 3))),
                states,
                penalized := np.array([[False, False, False], [False, True, False]]),
            ),
            (
                cost(
                    acceleration_weights={"angle": 1.0},
                    states=(states := data.state_batch(np.zeros((2, 2, 3)))),
                ),
                inputs := data.control_input_batch(np.zeros((2, 1, 3))),
                states,
                penalized := np.array([[False, False, False], [False, False, True]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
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
        penalized: Array,
    ) -> None:
        is_penalized = ~np.isclose(np.asarray(cost(inputs=inputs, states=states)), 0.0)

        assert np.array_equal(is_penalized, penalized)


class test_that_latest_external_pose_reference_is_used_in_planner_steps:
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
                    position_weights={"along": 1.0, "across": 1.0},
                ),
                sampler=stubs.Sampler.returns(
                    samples, when_nominal_input_is=nominal_input
                ),
            )

        return [
            (
                external := costs.tracking.reference.external(
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.8, y=0.0, angle=0.0)
                    ).query(times)
                ),
                replacement := trajectory.planar.pose.constant(
                    PlanarPose.of(x=0.0, y=0.8, angle=0.0)
                ).query(times),
                planner_with_external := planner(external),
                planner_with_replacement := planner(
                    costs.tracking.reference.external(replacement)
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
            "external",
            "replacement",
            "planner_with_external",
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
        external: ExternalPoseReference[ReferenceT],
        replacement: ReferenceT,
        planner_with_external: Mppi[StateT, InputSequenceT],
        planner_with_replacement: Mppi[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
        optimal_input: serial.OptimalInput[StateT, InputSequenceT],
    ) -> None:
        before = optimal_input(
            planner_with_external,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )
        external.replace(replacement)
        after = optimal_input(
            planner_with_external,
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
