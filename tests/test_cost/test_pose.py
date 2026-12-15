from typing import Sequence

from faran import (
    Costs,
    CostFunction,
    PlanarAmplitude,
    PlanarPoint,
    PlanarPose,
    PlanarPoseReference,
    FollowingPoseReference,
    costs as create_costs,
    trajectory,
    types,
)
from faran.types import PlanarPoseCoordinateWeights, PlanarPositionErrorWeights

from numtypes import Array, array

import numpy as np
from needy import needs
from pytest import approx

from tests.dsl import mppi as data, costs, backends, probe

with needs.modules(probe.jax):
    from faran.types import JaxCostFunction, JaxControlInputBatch, JaxCosts
    from faran.types import JaxStateBatch

    import jax
    import jax.numpy as jnp


class test_that_cost_is_zero_when_frame_follows_reference:
    @staticmethod
    def cases(data, create_costs, types, costs) -> Sequence[tuple]:
        return [
            (
                cost := create_costs.tracking.planar_pose(
                    reference=create_costs.tracking.reference.external(
                        types.planar_pose_reference(
                            poses=data.planar_pose_coordinates(
                                x=np.array([x_0 := 0.0, x_1 := 0.5, x_2 := 1.5]),
                                y=np.array([y_0 := 1.0, y_1 := 1.0, y_2 := 1.0]),
                                angle=np.array(
                                    [angle_0 := 0.2, angle_1 := 0.3, angle_2 := 0.5]
                                ),
                            ),
                            velocities=data.planar_pose_coordinates(
                                x=np.array([vx_0 := 1.0, vx_1 := 2.0, vx_2 := 4.0]),
                                y=np.array([vy_0 := 0.0, vy_1 := 0.0, vy_2 := 0.0]),
                                angle=np.array(
                                    [omega_0 := 0.2, omega_1 := 0.4, omega_2 := 0.8]
                                ),
                            ),
                            # The acceleration of the first time step is not penalized
                            accelerations=data.planar_pose_coordinates(
                                x=np.array([ax_0 := 9.0, ax_1 := 2.0, ax_2 := 4.0]),
                                y=np.array([ay_0 := 9.0, ay_1 := 0.0, ay_2 := 0.0]),
                                angle=np.array(
                                    [alpha_0 := 9.0, alpha_1 := 0.4, alpha_2 := 0.8]
                                ),
                            ),
                        )
                    ),
                    frame=costs.frame(
                        poses=lambda states: types.serial.poses.create(
                            x=states.array[:, 0],
                            y=states.array[:, 1],
                            angle=states.array[:, 2],
                        ),
                        velocities=lambda states: types.serial.velocities.create(
                            x=states.array[:, 3],
                            y=states.array[:, 4],
                            angular=states.array[:, 5],
                        ),
                    ),
                    time=types.time(step_size=0.5),
                    position_weights={"along": 1.0, "across": 2.0},
                    angle_weight=3.0,
                    velocity_weights={"x": 4.0, "y": 5.0, "angle": 6.0},
                    acceleration_weights={"x": 7.0, "y": 8.0, "angle": 9.0},
                ),
                inputs := data.control_input_batch(
                    np.zeros((T := 3, D_u := 1, M := 1))
                ),
                states := data.state_batch(
                    array(
                        [
                            [[x_0], [y_0], [angle_0], [vx_0], [vy_0], [omega_0]],
                            [[x_1], [y_1], [angle_1], [vx_1], [vy_1], [omega_1]],
                            [[x_2], [y_2], [angle_2], [vx_2], [vy_2], [omega_2]],
                        ],
                        shape=(T, D_x := 6, M),
                    )
                ),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states"],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
    ) -> None:
        assert np.allclose(cost(inputs=inputs, states=states), 0.0)


class test_that_gradient_of_cost_is_zero_when_frame_follows_reference:
    @staticmethod
    def cases(data, create_costs, types, costs) -> Sequence[tuple]:
        return [
            (
                cost := create_costs.tracking.planar_pose(
                    reference=create_costs.tracking.reference.external(
                        types.planar_pose_reference(
                            poses=data.planar_pose_coordinates(
                                x=np.array([x_0 := 0.0, x_1 := 0.5]),
                                y=np.array([y_0 := 1.0, y_1 := 1.0]),
                                angle=np.array([angle_0 := 0.2, angle_1 := 0.3]),
                            ),
                            velocities=data.planar_pose_coordinates(
                                x=np.zeros(2), y=np.zeros(2), angle=np.zeros(2)
                            ),
                            accelerations=data.planar_pose_coordinates(
                                x=np.zeros(2), y=np.zeros(2), angle=np.zeros(2)
                            ),
                        )
                    ),
                    frame=costs.frame(
                        poses=lambda states: types.serial.poses.create(
                            x=states.array[:, 0],
                            y=states.array[:, 1],
                            angle=states.array[:, 2],
                        ),
                        velocities=lambda states: types.serial.velocities.create(
                            x=states.array[:, 3],
                            y=states.array[:, 4],
                            angular=states.array[:, 5],
                        ),
                    ),
                    time=types.time(step_size=0.5),
                    position_weights={"along": 1.0, "across": 2.0},
                ),
                inputs := data.control_input_batch(
                    np.zeros((T := 2, D_u := 1, M := 1))
                ),
                states := data.state_batch(
                    array(
                        [
                            [[x_0], [y_0], [angle_0], [0.0], [0.0], [0.0]],
                            [[x_1], [y_1], [angle_1], [0.0], [0.0], [0.0]],
                        ],
                        shape=(T, D_x := 6, M),
                    )
                ),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states"],
        numpy=[],
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test(
        self,
        cost: "JaxCostFunction[JaxControlInputBatch, JaxStateBatch, JaxCosts]",
        inputs: "JaxControlInputBatch",
        states: "JaxStateBatch",
    ) -> None:
        def total_cost(array: jax.Array) -> jax.Array:
            return jnp.sum(
                cost(inputs=inputs, states=data.jax.state_batch(array)).array
            )

        gradient = jax.grad(total_cost)(states.array)

        assert np.allclose(gradient, 0.0)


class test_that_position_error_is_penalized_only_by_cost_terms_with_a_weight:
    @staticmethod
    def cases(data, create_costs, trajectory, types, costs) -> Sequence[tuple]:
        def cost(*, position_weights: PlanarPositionErrorWeights):
            return create_costs.tracking.planar_pose(
                reference=create_costs.tracking.reference.external(
                    # Facing along the y axis
                    trajectory.planar.pose.constant(
                        PlanarPose.of(x=0.0, y=0.0, angle=np.pi / 2)
                    ).query(np.zeros(1))
                ),
                frame=costs.frame(
                    poses=lambda states: types.serial.poses.create(
                        x=states.array[:, 0],
                        y=states.array[:, 1],
                        angle=states.array[:, 2],
                    ),
                    velocities=lambda states: types.serial.velocities.create(
                        x=states.array[:, 3],
                        y=states.array[:, 4],
                        angular=states.array[:, 5],
                    ),
                ),
                time=types.time(step_size=0.1),
                position_weights=position_weights,
            )

        def rollouts_across_and_along_reference():
            return data.state_batch(
                array(
                    [
                        [
                            [x_across := 2.0, x_along := 0.0],
                            [y_across := 0.0, y_along := 3.0],
                            [angle := np.pi / 2, angle],
                            [vx := 0.0, vx],
                            [vy := 0.0, vy],
                            [omega := 0.0, omega],
                        ]
                    ],
                    shape=(T := 1, D_x := 6, M := 2),
                )
            )

        return [
            (
                cost(position_weights={"along": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 2))
                ),
                states := rollouts_across_and_along_reference(),
                penalized := np.array([[False, True]]),
            ),
            (
                cost(position_weights={"across": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 2))
                ),
                states := rollouts_across_and_along_reference(),
                penalized := np.array([[True, False]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            trajectory=trajectory.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        penalized: Array,
    ) -> None:
        assert np.array_equal(
            costs.is_penalized(cost(inputs=inputs, states=states)), penalized
        )


class test_that_angle_error_wraps_around_at_half_turn:
    @staticmethod
    def cases(data, create_costs, trajectory, types, costs) -> Sequence[tuple]:
        return [
            (
                cost := create_costs.tracking.planar_pose(
                    reference=create_costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=0.0, y=0.0, angle=np.pi - 0.1)
                        ).query(np.zeros(1))
                    ),
                    frame=costs.frame(
                        poses=lambda states: types.serial.poses.create(
                            x=states.array[:, 0],
                            y=states.array[:, 1],
                            angle=states.array[:, 2],
                        ),
                        velocities=lambda states: types.serial.velocities.create(
                            x=states.array[:, 3],
                            y=states.array[:, 4],
                            angular=states.array[:, 5],
                        ),
                    ),
                    time=types.time(step_size=0.1),
                    angle_weight=1.0,
                ),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 2))
                ),
                # Both angles are 0.2 rad from the reference
                states := data.state_batch(
                    array(
                        [
                            [
                                [x := 0.0, x],
                                [y := 0.0, y],
                                [
                                    angle_across_half_turn := -np.pi + 0.1,
                                    angle_within_half_turn := np.pi - 0.3,
                                ],
                                [vx := 0.0, vx],
                                [vy := 0.0, vy],
                                [omega := 0.0, omega],
                            ]
                        ],
                        shape=(T, D_x := 6, M),
                    )
                ),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states"],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            trajectory=trajectory.jax,
            types=types.jax,
            costs=costs.jax,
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
    def cases(data, create_costs, trajectory, types, costs) -> Sequence[tuple]:
        return [
            (
                cost := create_costs.tracking.planar_pose(
                    reference=create_costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=1.0, y=1.0, angle=0.0)
                        ).query(np.zeros(1))
                    ),
                    frame=costs.frame(
                        poses=lambda states: types.serial.poses.create(
                            x=states.array[:, 0],
                            y=states.array[:, 1],
                            angle=states.array[:, 2],
                        ),
                        velocities=lambda states: types.serial.velocities.create(
                            x=states.array[:, 3],
                            y=states.array[:, 4],
                            angular=states.array[:, 5],
                        ),
                    ),
                    time=types.time(step_size=0.1),
                    position_weights={"along": 2.0, "across": 2.0},
                    tolerance=0.1,
                ),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 2))
                ),
                # 0.05 m and 0.3 m from the reference
                states := data.state_batch(
                    array(
                        [
                            [
                                [x := 1.0, x],
                                [y_within := 1.05, y_beyond := 1.3],
                                [angle := 0.0, angle],
                                [vx := 0.0, vx],
                                [vy := 0.0, vy],
                                [omega := 0.0, omega],
                            ]
                        ],
                        shape=(T, D_x := 6, M),
                    )
                ),
                penalized := np.array([[False, True]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            trajectory=trajectory.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        penalized: Array,
    ) -> None:
        assert np.array_equal(
            costs.is_penalized(cost(inputs=inputs, states=states)), penalized
        )


class test_that_position_penalty_increases_from_zero_beyond_tolerance:
    @staticmethod
    def cases(data, create_costs, trajectory, types, costs) -> Sequence[tuple]:
        return [
            (
                cost := create_costs.tracking.planar_pose(
                    reference=create_costs.tracking.reference.external(
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=1.0, y=1.0, angle=0.0)
                        ).query(np.zeros(1))
                    ),
                    frame=costs.frame(
                        poses=lambda states: types.serial.poses.create(
                            x=states.array[:, 0],
                            y=states.array[:, 1],
                            angle=states.array[:, 2],
                        ),
                        velocities=lambda states: types.serial.velocities.create(
                            x=states.array[:, 3],
                            y=states.array[:, 4],
                            angular=states.array[:, 5],
                        ),
                    ),
                    time=types.time(step_size=0.1),
                    position_weights={"along": 2.0, "across": 2.0},
                    tolerance=0.1,
                ),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 4))
                ),
                # 0.1 m, 0.101 m, 0.2 m and 0.3 m from the reference
                states := data.state_batch(
                    array(
                        [
                            [
                                [x := 1.0, x, x, x],
                                [
                                    y_at_tolerance := 1.1,
                                    y_just_beyond := 1.101,
                                    y_further := 1.2,
                                    y_furthest := 1.3,
                                ],
                                [angle := 0.0, angle, angle, angle],
                                [vx := 0.0, vx, vx, vx],
                                [vy := 0.0, vy, vy, vy],
                                [omega := 0.0, omega, omega, omega],
                            ]
                        ],
                        shape=(T, D_x := 6, M),
                    )
                ),
                zero_cost_indices := [(0, 0)],
                nearly_zero_cost_indices := [(0, 1)],
                increasing_cost_indices := [(0, 0), (0, 1), (0, 2), (0, 3)],
            ),
        ]

    @backends.parametrize(
        [
            "cost",
            "inputs",
            "states",
            "zero_cost_indices",
            "nearly_zero_cost_indices",
            "increasing_cost_indices",
        ],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            trajectory=trajectory.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        zero_cost_indices: list[tuple[int, int]],
        nearly_zero_cost_indices: list[tuple[int, int]],
        increasing_cost_indices: list[tuple[int, int]],
    ) -> None:
        J = np.asarray(cost(inputs=inputs, states=states))

        assert all([J[t, m] == approx(0.0) for t, m in zero_cost_indices]), (
            f"Cost should be zero at the tolerance. Got costs: {J}"
        )
        assert all(
            [J[t, m] == approx(0.0, abs=1e-4) for t, m in nearly_zero_cost_indices]
        ), f"Cost should start from zero beyond the tolerance. Got costs: {J}"
        assert all(
            [
                J[t, m] < J[next_t, next_m]
                for (t, m), (next_t, next_m) in zip(
                    increasing_cost_indices, increasing_cost_indices[1:]
                )
            ]
        ), (
            f"Cost should increase with the distance beyond the tolerance. Got costs: {J}"
        )


class test_that_velocity_error_is_penalized_only_by_cost_terms_with_a_weight:
    @staticmethod
    def cases(data, create_costs, trajectory, types, costs) -> Sequence[tuple]:
        def cost(*, velocity_weights: PlanarPoseCoordinateWeights):
            return create_costs.tracking.planar_pose(
                # At rest at the origin
                reference=create_costs.tracking.reference.external(
                    trajectory.planar.pose.constant(PlanarPose.origin()).query(
                        np.zeros(1)
                    )
                ),
                frame=costs.frame(
                    poses=lambda states: types.serial.poses.create(
                        x=states.array[:, 0],
                        y=states.array[:, 1],
                        angle=states.array[:, 2],
                    ),
                    velocities=lambda states: types.serial.velocities.create(
                        x=states.array[:, 3],
                        y=states.array[:, 4],
                        angular=states.array[:, 5],
                    ),
                ),
                time=types.time(step_size=0.5),
                velocity_weights=velocity_weights,
            )

        def unit_velocity_per_coordinate():
            return data.state_batch(
                array(
                    [
                        [
                            [x := 0.0, x, x],
                            [y := 0.0, y, y],
                            [angle := 0.0, angle, angle],
                            [vx := 1.0, at_rest := 0.0, at_rest],
                            [at_rest, vy := 1.0, at_rest],
                            [at_rest, at_rest, omega := 1.0],
                        ]
                    ],
                    shape=(T := 1, D_x := 6, M := 3),
                )
            )

        return [
            (
                cost(velocity_weights={"x": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 3))
                ),
                states := unit_velocity_per_coordinate(),
                penalized := np.array([[True, False, False]]),
            ),
            (
                cost(velocity_weights={"y": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 3))
                ),
                states := unit_velocity_per_coordinate(),
                penalized := np.array([[False, True, False]]),
            ),
            (
                cost(velocity_weights={"angle": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 1, D_u := 1, M := 3))
                ),
                states := unit_velocity_per_coordinate(),
                penalized := np.array([[False, False, True]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            trajectory=trajectory.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        penalized: Array,
    ) -> None:
        assert np.array_equal(
            costs.is_penalized(cost(inputs=inputs, states=states)), penalized
        )


class test_that_acceleration_error_is_penalized_only_by_cost_terms_with_a_weight:
    @staticmethod
    def cases(data, create_costs, trajectory, types, costs) -> Sequence[tuple]:
        def cost(*, acceleration_weights: PlanarPoseCoordinateWeights):
            return create_costs.tracking.planar_pose(
                # At rest at the origin
                reference=create_costs.tracking.reference.external(
                    trajectory.planar.pose.constant(PlanarPose.origin()).query(
                        np.zeros(2)
                    )
                ),
                frame=costs.frame(
                    poses=lambda states: types.serial.poses.create(
                        x=states.array[:, 0],
                        y=states.array[:, 1],
                        angle=states.array[:, 2],
                    ),
                    velocities=lambda states: types.serial.velocities.create(
                        x=states.array[:, 3],
                        y=states.array[:, 4],
                        angular=states.array[:, 5],
                    ),
                ),
                time=types.time(step_size=0.5),
                acceleration_weights=acceleration_weights,
            )

        def unit_acceleration_per_coordinate():
            return data.state_batch(
                array(
                    [
                        [
                            [x := 0.0, x, x],
                            [y := 0.0, y, y],
                            [angle := 0.0, angle, angle],
                            [vx_0 := 1.0, at_rest := 0.0, at_rest],
                            [at_rest, vy_0 := 1.0, at_rest],
                            [at_rest, at_rest, omega_0 := 1.0],
                        ],
                        [
                            [x, x, x],
                            [y, y, y],
                            [angle, angle, angle],
                            [vx_1 := 2.0, at_rest, at_rest],
                            [at_rest, vy_1 := 2.0, at_rest],
                            [at_rest, at_rest, omega_1 := 2.0],
                        ],
                    ],
                    shape=(T := 2, D_x := 6, M := 3),
                )
            )

        return [
            (
                cost(acceleration_weights={"x": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 2, D_u := 1, M := 3))
                ),
                states := unit_acceleration_per_coordinate(),
                # The acceleration of the first time step is not penalized
                penalized := np.array([[False, False, False], [True, False, False]]),
            ),
            (
                cost(acceleration_weights={"y": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 2, D_u := 1, M := 3))
                ),
                states := unit_acceleration_per_coordinate(),
                penalized := np.array([[False, False, False], [False, True, False]]),
            ),
            (
                cost(acceleration_weights={"angle": 1.0}),
                inputs := data.control_input_batch(
                    np.zeros((T := 2, D_u := 1, M := 3))
                ),
                states := unit_acceleration_per_coordinate(),
                penalized := np.array([[False, False, False], [False, False, True]]),
            ),
        ]

    @backends.parametrize(
        ["cost", "inputs", "states", "penalized"],
        numpy=cases(
            data=data.numpy,
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
            costs=costs.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            create_costs=create_costs.jax,
            trajectory=trajectory.jax,
            types=types.jax,
            costs=costs.jax,
        ),
    )
    def test[InputBatchT, StateBatchT, CostsT: Costs](
        self,
        cost: CostFunction[InputBatchT, StateBatchT, CostsT],
        inputs: InputBatchT,
        states: StateBatchT,
        penalized: Array,
    ) -> None:
        assert np.array_equal(
            costs.is_penalized(cost(inputs=inputs, states=states)), penalized
        )


class test_that_trajectory_of_following_reference_is_shifted_when_start_step_is_provided:
    @staticmethod
    def cases(create_costs, trajectory, types) -> Sequence[tuple]:
        return [
            (
                reference := create_costs.tracking.reference.following(
                    circle := trajectory.planar.pose.circle(
                        center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
                    ),
                    horizon=3,
                    time=types.time(step_size=(step_size := 0.1)),
                ),
                start_steps := (),
                expected := circle.query(step_size * np.array([1, 2, 3])),
            ),
            (
                reference := create_costs.tracking.reference.following(
                    sinusoid := trajectory.planar.pose.sinusoid(
                        center=PlanarPose.of(x=0.4, y=0.3, angle=0.2),
                        amplitude=PlanarAmplitude.of(x=0.2, y=0.1, angle=0.5),
                        period=2.0,
                    ),
                    horizon=2,
                    time=types.time(step_size=(step_size := 0.25)),
                ),
                start_steps := (4,),
                expected := sinusoid.query(step_size * np.array([5, 6])),
            ),
            (
                reference := create_costs.tracking.reference.following(
                    sinusoid := trajectory.planar.pose.sinusoid(
                        center=PlanarPose.of(x=0.4, y=0.3, angle=0.2),
                        amplitude=PlanarAmplitude.of(x=0.2, y=0.1, angle=0.5),
                        period=2.0,
                    ),
                    horizon=3,
                    time=types.time(step_size=(step_size := 0.1)),
                ),
                start_steps := (20, 5),
                expected := sinusoid.query(step_size * np.array([6, 7, 8])),
            ),
        ]

    @backends.parametrize(
        ["reference", "start_steps", "expected"],
        numpy=cases(
            create_costs=create_costs.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_costs=create_costs.jax, trajectory=trajectory.jax, types=types.jax
        ),
    )
    def test[ReferenceT: PlanarPoseReference](
        self,
        reference: FollowingPoseReference[ReferenceT],
        start_steps: Sequence[int],
        expected: ReferenceT,
    ) -> None:
        for step in start_steps:
            reference.start_at(step=step)

        provided = reference()

        assert np.allclose(provided.poses(), expected.poses())
        assert np.allclose(provided.velocities(), expected.velocities())
        assert np.allclose(provided.accelerations(), expected.accelerations())
