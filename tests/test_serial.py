from typing import Callable, Sequence

from faran import (
    model as create_model,
    metrics,
    collectors,
    types,
    DynamicalModel,
    Mppi,
    MetricRegistry,
    EnergyMetric,
    MomentumMetric,
)
from faran.types import EnergyModel, MomentumModel

from numtypes import Array

import numpy as np
from pytest import approx

from tests.dsl import mppi as data, stubs, backends, serial

type State = types.serial.State
type StateSequence = types.serial.StateSequence
type ControlInputSequence = types.serial.ControlInputSequence
type WrenchSequence = types.serial.WrenchSequence


class test_that_joint_order_is_retained_in_state:
    @staticmethod
    def cases(serial_types) -> Sequence[tuple]:
        return [
            (
                state := serial_types.state.create(
                    # One per joint, from the mount outward
                    positions=(positions := np.array([0.2, 0.9, -0.4])),
                    velocities=(velocities := np.array([0.1, -0.3, 0.8])),
                ),
                expected_positions := np.array(positions),
                expected_velocities := np.array(velocities),
            ),
        ]

    @backends.parametrize(
        ["state", "expected_positions", "expected_velocities"],
        numpy=cases(serial_types=types.numpy.serial),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial),
    )
    def test(
        self,
        state: State,
        expected_positions: Array,
        expected_velocities: Array,
    ) -> None:
        assert np.allclose(state.positions(), expected_positions)
        assert np.allclose(state.velocities(), expected_velocities)


class test_that_joint_order_is_retained_in_control_inputs:
    @staticmethod
    def cases(serial_types) -> Sequence[tuple]:
        return [
            (
                inputs := serial_types.control_input_sequence.create(
                    # One row per time step, one column per joint
                    efforts=(efforts := np.array([[5.0, 1.0, -2.0]]))
                ),
                expected_efforts := efforts,
            ),
        ]

    @backends.parametrize(
        ["inputs", "expected_efforts"],
        numpy=cases(serial_types=types.numpy.serial),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial),
    )
    def test(self, inputs: ControlInputSequence, expected_efforts: Array) -> None:
        assert np.allclose(inputs.efforts(), expected_efforts)


class test_that_revolute_joint_turns_link_about_its_origin:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=1.0,
                            # Relative to the link's own frame
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.1,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                # Pose in the parent's link frame at joint angle zero
                                origin=serial_types.pose(
                                    x=(origin_x := 1.0),
                                    y=(origin_y := 0.5),
                                    angle=(origin_angle := np.pi / 4),
                                )
                            ),
                            mass=1.0,
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.1,
                        ),
                    ],
                    # Pulls along -y
                    gravity=9.81,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array(
                                [
                                    # Each joint angle is relative to the parent link
                                    parent_angle := np.pi / 2,
                                    joint_angle := 0.3,
                                ]
                            ),
                            velocities=np.array([0.0, 0.0]),
                        )
                    ]
                ).batched(),
                # The parent link turns the origin (x, y) a quarter turn to (-y, x)
                expected_x := -origin_y,
                expected_y := origin_x,
                expected_heading := parent_angle + origin_angle + joint_angle,
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_x", "expected_y", "expected_heading"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT,
        WrenchSequenceT,
    ](
        self,
        model: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        states: StateBatchT,
        expected_x: float,
        expected_y: float,
        expected_heading: float,
    ) -> None:
        # Link 0 is the mount
        pose = model.pose(states, link=2)

        assert np.allclose(pose.x(), expected_x)
        assert np.allclose(pose.y(), expected_y)
        assert np.allclose(pose.heading(), expected_heading)


class test_that_prismatic_joint_slides_link_along_its_x_axis:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=1.0,
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.1,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                origin=serial_types.pose(
                                    x=(origin_x := 1.0),
                                    y=(origin_y := 0.5),
                                    angle=(origin_angle := np.pi / 2),
                                )
                            ),
                            mass=1.0,
                        ),
                    ],
                    gravity=9.81,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array(
                                [parent_angle := np.pi / 2, distance := 0.3]
                            ),
                            velocities=np.array([0.0, 0.0]),
                        )
                    ]
                ).batched(),
                # The origin turns to (-y, x), and the link's x axis points along -x
                expected_x := -origin_y - distance,
                expected_y := origin_x,
                expected_heading := parent_angle + origin_angle,
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_x", "expected_y", "expected_heading"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT,
        WrenchSequenceT,
    ](
        self,
        model: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        states: StateBatchT,
        expected_x: float,
        expected_y: float,
        expected_heading: float,
    ) -> None:
        pose = model.pose(states, link=2)

        assert np.allclose(pose.x(), expected_x)
        assert np.allclose(pose.y(), expected_y)
        assert np.allclose(pose.heading(), expected_heading)


class test_that_energy_of_resting_upright_link_is_its_potential_energy:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=0.1,
                        )
                    ],
                    cart_mass=3.0,
                    gravity=(gravity := 10.0),
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            # The cart comes first, and angle zero points along +x
                            positions=np.array([0.0, upright := np.pi / 2]),
                            velocities=np.array([0.0, 0.0]),
                        )
                    ]
                ).batched(),
                expected_kinetic := np.array([[0.0]]),
                # m g c, with the center of mass at height c above the joint
                expected_potential := np.array([[mass * gravity * center_of_mass]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_kinetic", "expected_potential"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: EnergyModel[StateBatchT],
        states: StateBatchT,
        expected_kinetic: Array,
        expected_potential: Array,
    ) -> None:
        energy = model.energy(states)

        assert np.allclose(energy.kinetic(), expected_kinetic, atol=1e-6)
        assert np.allclose(energy.potential(), expected_potential)


class test_that_horizontal_link_with_raised_center_of_mass_has_potential_energy:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point(y=(height := 0.5)),
                            inertia=0.1,
                        )
                    ],
                    gravity=(gravity := 10.0),
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([horizontal := 0.0]),
                            velocities=np.array([0.0]),
                        )
                    ]
                ).batched(),
                # m g h
                expected_potential := np.array([[mass * gravity * height]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_potential"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: EnergyModel[StateBatchT],
        states: StateBatchT,
        expected_potential: Array,
    ) -> None:
        assert np.allclose(model.energy(states).potential(), expected_potential)


class test_that_energy_of_spinning_link_includes_kinetic_energy_of_center_of_mass:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=(inertia := 0.1),
                        )
                    ],
                    cart_mass=3.0,
                    gravity=10.0,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([0.0, 0.0]),
                            velocities=np.array([0.0, angular_velocity := 2.0]),
                        )
                    ]
                ).batched(),
                # Parallel axis theorem: ½ (I + m c²) ω²
                expected_energy := np.array(
                    [[0.5 * (inertia + mass * center_of_mass**2) * angular_velocity**2]]
                ),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_energy"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: EnergyModel[StateBatchT],
        states: StateBatchT,
        expected_energy: Array,
    ) -> None:
        assert np.allclose(model.energy(states).total(), expected_energy)


class test_that_energy_of_moving_cart_with_massless_link_is_cart_kinetic_energy:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=0.0,
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.0,
                        )
                    ],
                    cart_mass=(cart_mass := 3.0),
                    gravity=10.0,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([5.0, 0.3]),
                            velocities=np.array([cart_velocity := 2.0, 0.0]),
                        )
                    ]
                ).batched(),
                # ½ m v²
                expected_energy := np.array([[0.5 * cart_mass * cart_velocity**2]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_energy"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: EnergyModel[StateBatchT],
        states: StateBatchT,
        expected_energy: Array,
    ) -> None:
        assert np.allclose(model.energy(states).total(), expected_energy)


class test_that_motion_of_outer_link_caused_by_inner_joint_is_included_in_energy:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_resting_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=0.0,
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.0,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose(x=(inner_length := 1.0))
                            ),
                            mass=(outer_mass := 2.0),
                            inertia=0.0,
                        ),
                    ],
                    horizon=1,
                    gravity=10.0,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([0.0, 0.0]),
                            velocities=np.array([inner_angular_velocity := 3.0, 0.0]),
                        )
                    ]
                ).batched(),
                # The outer mass moves with the inner tip at L ω: ½ m (L ω)²
                expected_energy := np.array(
                    [[0.5 * outer_mass * (inner_length * inner_angular_velocity) ** 2]]
                ),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_energy"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: EnergyModel[StateBatchT],
        states: StateBatchT,
        expected_energy: Array,
    ) -> None:
        assert np.allclose(model.energy(states).total(), expected_energy)


class test_that_motion_of_moving_mount_is_included_in_energy:
    @staticmethod
    def cases(create_serial, serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.upper_body(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.1,
                        )
                    ],
                    mount_motion=create_serial.provider.stored_motion(
                        serial_types.motion.create(
                            x=0.0,
                            y=0.0,
                            heading=0.0,
                            velocity_x=(mount_speed := 1.0),
                            velocity_y=0.0,
                            angular_velocity=0.0,
                            acceleration_x=np.zeros(1),
                            acceleration_y=np.zeros(1),
                            angular_acceleration=np.zeros(1),
                        )
                    ),
                    gravity=10.0,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([0.0]), velocities=np.array([0.0])
                        )
                    ]
                ).batched(),
                # ½ m v², since the link moves with the mount
                expected_kinetic := np.array([[0.5 * mass * mount_speed**2]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_kinetic"],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
        ),
    )
    def test[StateBatchT](
        self,
        model: EnergyModel[StateBatchT],
        states: StateBatchT,
        expected_kinetic: Array,
    ) -> None:
        assert np.allclose(model.energy(states).kinetic(), expected_kinetic)


class test_that_resting_link_is_included_in_momentum_of_moving_cart:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(link_mass := 2.0),
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.1,
                        )
                    ],
                    cart_mass=(cart_mass := 3.0),
                    gravity=10.0,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([0.0, 0.0]),
                            velocities=np.array([cart_velocity := 2.0, 0.0]),
                        )
                    ]
                ).batched(),
                # (M + m) v, since the link moves with the cart
                expected_horizontal := np.array(
                    [[(cart_mass + link_mass) * cart_velocity]]
                ),
                expected_vertical := np.array([[0.0]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_horizontal", "expected_vertical"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: MomentumModel[StateBatchT],
        states: StateBatchT,
        expected_horizontal: Array,
        expected_vertical: Array,
    ) -> None:
        momentum = model.momentum(states)

        assert np.allclose(momentum.horizontal(), expected_horizontal)
        assert np.allclose(momentum.vertical(), expected_vertical, atol=1e-6)


class test_that_momentum_of_link_turning_counterclockwise_points_along_negative_x:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=0.1,
                        )
                    ],
                    cart_mass=3.0,
                    gravity=10.0,
                    time_step_size=0.01,
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array([0.0, upright := np.pi / 2]),
                            velocities=np.array([0.0, angular_velocity := 2.0]),
                        )
                    ]
                ).batched(),
                # The center of mass moves along negative x at c ω: -m c ω
                expected_horizontal := np.array(
                    [[-mass * center_of_mass * angular_velocity]]
                ),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_horizontal"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[StateBatchT](
        self,
        model: MomentumModel[StateBatchT],
        states: StateBatchT,
        expected_horizontal: Array,
    ) -> None:
        assert np.allclose(model.momentum(states).horizontal(), expected_horizontal)


class test_that_simulating_individual_steps_matches_horizon_simulation:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                model := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time_step_size=0.02,
                    substep_count=3,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=(efforts := rng.normal(size=(15, 4)))
                ),
                step_inputs := [
                    serial_types.control_input_sequence.create(efforts=effort[None, :])
                    for effort in efforts
                ],
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 1.0, -0.5, 0.3]),
                    velocities=np.array([0.0, 0.0, 0.0, 0.0]),
                ),
            ),
        ]

    @backends.parametrize(
        ["model", "inputs", "step_inputs", "initial_state"],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT: State,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
    ](
        self,
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        inputs: InputSequenceT,
        step_inputs: Sequence[InputSequenceT],
        initial_state: StateT,
    ) -> None:
        states = []
        state = initial_state

        for step_input in step_inputs:
            state = model.step(step_input, state)
            states.append(np.asarray(state))

        assert np.allclose(states, model.forward(inputs, initial_state))


class test_that_inputs_beyond_limits_are_treated_as_inputs_at_limits:
    @staticmethod
    def cases(create_serial, serial_types) -> Sequence[tuple]:
        return [
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.fixed(),
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                effort_limits=(-5.0, cart_upper_limit := 5.0)
                            ),
                            mass=3.0,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                effort_limits=(link_lower_limit := -2.0, 3.0)
                            ),
                            mass=1.2,
                            center_of_mass=serial_types.point(x=0.3),
                            inertia=0.036,
                        ),
                    ],
                    tip_wrench=create_serial.tip_wrench.none(),
                    gravity=9.81,
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time_step_size=0.01, substep_count=2
                    ),
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.tile([20.0, -10.0], (horizon := 20, 1)),
                ),
                inputs_at_limits := serial_types.control_input_sequence.create(
                    efforts=np.tile([cart_upper_limit, link_lower_limit], (horizon, 1)),
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 0.5]), velocities=np.array([0.0, 0.0])
                ),
            ),
        ]

    @backends.parametrize(
        ["model", "inputs", "inputs_at_limits", "initial_state"],
        numpy=cases(
            create_serial=create_model.numpy.serial, serial_types=types.numpy.serial
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial, serial_types=types.jax.serial
        ),
    )
    def test[
        StateT,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
    ](
        self,
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        inputs: InputSequenceT,
        inputs_at_limits: InputSequenceT,
        initial_state: StateT,
    ) -> None:
        assert np.allclose(
            model.forward(inputs, initial_state),
            model.forward(inputs_at_limits, initial_state),
        )


class test_that_horizontal_chain_is_held_at_rest_by_joint_torques_that_balance_gravity:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_resting_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(inner_mass := 0.8),
                            center_of_mass=serial_types.point(
                                x=(inner_center_of_mass := 0.25)
                            ),
                            inertia=0.017,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose(x=(inner_length := 0.5))
                            ),
                            mass=(outer_mass := 0.4),
                            center_of_mass=serial_types.point(
                                x=(outer_center_of_mass := 0.15)
                            ),
                            inertia=0.003,
                        ),
                    ],
                    horizon=(horizon := 50),
                    gravity=(gravity := 9.81),
                    time_step_size=0.01,
                    substep_count=4,
                ),
                inputs := serial_types.control_input_sequence.create(
                    # Each joint holds the moment of the weights outside it: g Σ m d
                    efforts=np.tile(
                        [
                            gravity
                            * (
                                inner_mass * inner_center_of_mass
                                + outer_mass * (inner_length + outer_center_of_mass)
                            ),
                            gravity * outer_mass * outer_center_of_mass,
                        ],
                        (horizon, 1),
                    ),
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 0.0]), velocities=np.array([0.0, 0.0])
                ),
                expected_positions := np.zeros((horizon, 2)),
                expected_velocities := np.zeros((horizon, 2)),
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_positions",
            "expected_velocities",
        ],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
    ](
        self,
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        inputs: InputSequenceT,
        initial_state: StateT,
        expected_positions: Array,
        expected_velocities: Array,
    ) -> None:
        states = model.forward(inputs, initial_state)

        assert np.allclose(states.positions(), expected_positions, atol=1e-5)
        assert np.allclose(states.velocities(), expected_velocities, atol=1e-5)


class test_that_vertical_sliding_link_is_held_at_rest_by_effort_equal_to_its_weight:
    @staticmethod
    def cases(create_serial, serial_types) -> Sequence[tuple]:
        return [
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.fixed(),
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                origin=serial_types.pose(angle=(vertical := np.pi / 2))
                            ),
                            mass=(mass := 2.0),
                        )
                    ],
                    tip_wrench=create_serial.tip_wrench.none(),
                    gravity=(gravity := 9.81),
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time_step_size=0.01, substep_count=4
                    ),
                ),
                inputs := serial_types.control_input_sequence.create(
                    # The weight m g
                    efforts=np.full((horizon := 50, 1), mass * gravity)
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_positions := np.zeros((horizon, 1)),
                expected_velocities := np.zeros((horizon, 1)),
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_positions",
            "expected_velocities",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial, serial_types=types.numpy.serial
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial, serial_types=types.jax.serial
        ),
    )
    def test[
        StateT,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
    ](
        self,
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        inputs: InputSequenceT,
        initial_state: StateT,
        expected_positions: Array,
        expected_velocities: Array,
    ) -> None:
        states = model.forward(inputs, initial_state)

        assert np.allclose(states.positions(), expected_positions, atol=1e-5)
        assert np.allclose(states.velocities(), expected_velocities, atol=1e-5)


class test_that_link_is_held_at_rest_by_effort_that_balances_moment_of_tip_force:
    @staticmethod
    def cases(create_serial, serial_types) -> Sequence[tuple]:
        return [
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.fixed(),
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=1.0,
                            center_of_mass=serial_types.point(x=0.5),
                            inertia=0.1,
                        )
                    ],
                    tip_wrench=create_serial.tip_wrench.provided(
                        create_serial.provider.stored_tip_wrench(
                            serial_types.wrench_sequence.create(
                                force_x=np.full(horizon := 50, force_x := 2.0),
                                force_y=np.full(horizon, force_y := -3.0),
                                moment=np.zeros(horizon),
                            )
                        ),
                        # Relative to the last link's frame
                        point=serial_types.point(
                            x=(point_x := 0.8), y=(point_y := 0.2)
                        ),
                    ),
                    gravity=0.0,
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time_step_size=0.01, substep_count=4
                    ),
                ),
                inputs := serial_types.control_input_sequence.create(
                    # Cancels the moment of the force about the joint: -(x F_y - y F_x)
                    efforts=np.full(
                        (horizon, 1), -(point_x * force_y - point_y * force_x)
                    )
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_positions := np.zeros((horizon, 1)),
                expected_velocities := np.zeros((horizon, 1)),
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_positions",
            "expected_velocities",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial, serial_types=types.numpy.serial
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial, serial_types=types.jax.serial
        ),
    )
    def test[
        StateT,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
    ](
        self,
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        inputs: InputSequenceT,
        initial_state: StateT,
        expected_positions: Array,
        expected_velocities: Array,
    ) -> None:
        states = model.forward(inputs, initial_state)

        assert np.allclose(states.positions(), expected_positions, atol=1e-5)
        assert np.allclose(states.velocities(), expected_velocities, atol=1e-5)


class test_that_mount_wrench_of_hanging_chain_at_rest_is_its_weight:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_resting_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(inner_mass := 0.8),
                            center_of_mass=serial_types.point(x=0.25),
                            inertia=0.017,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose(x=0.5)
                            ),
                            mass=(outer_mass := 0.4),
                            center_of_mass=serial_types.point(x=0.15),
                            inertia=0.003,
                        ),
                    ],
                    horizon=(horizon := 5),
                    gravity=(gravity := 9.81),
                    time_step_size=0.01,
                    substep_count=4,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon, 2))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([hanging := -np.pi / 2, 0.0]),
                    velocities=np.array([0.0, 0.0]),
                ),
                expected_force_x := 0.0,
                # The total weight (m₁ + m₂) g, pointing up
                expected_force_y := (inner_mass + outer_mass) * gravity,
                expected_moment := 0.0,
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_force_x",
            "expected_force_y",
            "expected_moment",
        ],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT,
        WrenchSequenceT: WrenchSequence,
    ](
        self,
        model: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        inputs: InputSequenceT,
        initial_state: StateT,
        expected_force_x: float,
        expected_force_y: float,
        expected_moment: float,
    ) -> None:
        # Joint 0 attaches the first link to the mount
        wrenches = model.joint_wrenches(inputs, initial_state, joint=0)

        assert np.allclose(wrenches.force_x(), expected_force_x, atol=1e-5)
        assert np.allclose(wrenches.force_y(), expected_force_y, atol=1e-5)
        assert np.allclose(wrenches.moment(), expected_moment, atol=1e-5)


class test_that_moment_of_rail_wrench_on_resting_cart_is_taken_about_rail_origin:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(), mass=(mass := 3.0)
                        )
                    ],
                    gravity=(gravity := 9.81),
                    time_step_size=0.01,
                    substep_count=4,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon := 5, 1))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([distance := 2.0]), velocities=np.array([0.0])
                ),
                expected_force_x := 0.0,
                # The rail carries the weight m g at a distance d from its origin
                expected_force_y := mass * gravity,
                expected_moment := distance * mass * gravity,
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_force_x",
            "expected_force_y",
            "expected_moment",
        ],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT,
        WrenchSequenceT: WrenchSequence,
    ](
        self,
        model: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        inputs: InputSequenceT,
        initial_state: StateT,
        expected_force_x: float,
        expected_force_y: float,
        expected_moment: float,
    ) -> None:
        wrenches = model.joint_wrenches(inputs, initial_state, joint=0)

        assert np.allclose(wrenches.force_x(), expected_force_x, atol=1e-5)
        assert np.allclose(wrenches.force_y(), expected_force_y, atol=1e-5)
        assert np.allclose(wrenches.moment(), expected_moment, atol=1e-5)


class test_that_single_link_swings_with_physical_pendulum_period_when_angle_is_small:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_resting_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 1.0),
                            center_of_mass=serial_types.point(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=(inertia := 1 / 12),
                        )
                    ],
                    horizon=(horizon := 2000),
                    gravity=(gravity := 9.81),
                    time_step_size=(time_step_size := 0.001),
                    substep_count=1,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([(hanging := -np.pi / 2) + (amplitude := 0.01)]),
                    velocities=np.array([0.0]),
                ),
                # Physical pendulum: T = 2π √((I + m c²) / (m g c))
                period_steps := round(
                    2
                    * np.pi
                    * np.sqrt(
                        (inertia + mass * center_of_mass**2)
                        / (mass * gravity * center_of_mass)
                    )
                    / time_step_size
                ),
                expected_angle_after_half_period := hanging - amplitude,
                expected_angle_after_period := hanging + amplitude,
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "period_steps",
            "expected_angle_after_half_period",
            "expected_angle_after_period",
        ],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[
        StateT,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
    ](
        self,
        model: DynamicalModel[
            StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
        ],
        inputs: InputSequenceT,
        initial_state: StateT,
        period_steps: int,
        expected_angle_after_half_period: float,
        expected_angle_after_period: float,
    ) -> None:
        angles = np.asarray(model.forward(inputs, initial_state).positions())[:, 0]

        assert angles[period_steps // 2 - 1] == approx(
            expected_angle_after_half_period, abs=5e-4
        )
        assert angles[period_steps - 1] == approx(expected_angle_after_period, abs=5e-4)


class test_that_mount_pose_follows_mount_motion_with_constant_acceleration:
    @staticmethod
    def cases(create_serial, serial_types, serial, data) -> Sequence[tuple]:
        return [
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links()[2:],
                    mount_motion=create_serial.provider.stored_motion(
                        serial_types.motion.create(
                            x=(x := 1.0),
                            y=(y := 2.0),
                            heading=(heading := 0.5),
                            velocity_x=(velocity_x := 0.5),
                            velocity_y=(velocity_y := -0.2),
                            angular_velocity=(angular_velocity := 0.1),
                            acceleration_x=np.full(
                                horizon := 1000, acceleration_x := 0.3
                            ),
                            acceleration_y=np.full(horizon, acceleration_y := -0.4),
                            angular_acceleration=np.full(
                                horizon, angular_acceleration := 0.2
                            ),
                        )
                    ),
                    gravity=9.81,
                    time_step_size=(time_step_size := 0.001),
                    substep_count=1,
                ),
                inputs := data.control_input_batch(np.zeros((horizon, 1, 1))),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_x := x
                + velocity_x
                * (times := (time_step_size * np.arange(1, horizon + 1))[:, None])
                + 0.5 * acceleration_x * times**2,
                expected_y := y + velocity_y * times + 0.5 * acceleration_y * times**2,
                expected_heading := heading
                + angular_velocity * times
                + 0.5 * angular_acceleration * times**2,
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_x",
            "expected_y",
            "expected_heading",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            data=data.jax,
        ),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT,
        WrenchSequenceT,
    ](
        self,
        model: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        inputs: InputBatchT,
        initial_state: StateT,
        expected_x: Array,
        expected_y: Array,
        expected_heading: Array,
    ) -> None:
        states = model.simulate(inputs, initial_state)

        pose = model.pose(states, link=0)

        assert np.allclose(pose.x(), expected_x, atol=1e-3)
        assert np.allclose(pose.y(), expected_y, atol=1e-3)
        assert np.allclose(pose.heading(), expected_heading, atol=1e-3)


class test_that_energy_drift_halves_when_time_step_halves_and_inputs_are_zero:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            # Chain on a rail.
            (
                coarse := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time_step_size=0.002,
                    substep_count=1,
                ),
                fine := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time_step_size=0.001,
                    substep_count=1,
                ),
                coarse_inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((500, 4))
                ),
                fine_inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((1000, 4))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 1.2, -0.8, 0.5]),
                    velocities=np.array([0.0, 0.0, 0.0, 0.0]),
                ),
                energy_drift := serial.energy_drift,
            ),
            # Chain with a sliding link.
            (
                coarse := serial.chain_on_fixed_mount(
                    links=(
                        links := [
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(),
                                mass=1.0,
                                center_of_mass=serial_types.point(x=0.25),
                                inertia=0.02,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.prismatic(
                                    origin=serial_types.pose(x=0.5, angle=0.3)
                                ),
                                mass=0.7,
                                center_of_mass=serial_types.point(x=0.1),
                                inertia=0.01,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(
                                    origin=serial_types.pose(x=0.2)
                                ),
                                mass=0.5,
                                center_of_mass=serial_types.point(x=0.2),
                                inertia=0.007,
                            ),
                        ]
                    ),
                    gravity=9.81,
                    time_step_size=0.002,
                    substep_count=1,
                ),
                fine := serial.chain_on_fixed_mount(
                    links=links, gravity=9.81, time_step_size=0.001, substep_count=1
                ),
                coarse_inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((500, 3))
                ),
                fine_inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((1000, 3))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.6, 0.15, -0.8]),
                    velocities=np.array([1.5, 0.4, -2.0]),
                ),
                energy_drift := serial.energy_drift,
            ),
            # Chain with offset joints and centers of mass.
            (
                coarse := serial.chain_on_fixed_mount(
                    links=(
                        links := [
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(
                                    origin=serial_types.pose(x=0.1, y=-0.05, angle=0.2)
                                ),
                                mass=1.0,
                                center_of_mass=serial_types.point(x=0.25, y=0.08),
                                inertia=0.02,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.prismatic(
                                    origin=serial_types.pose(x=0.5, y=0.1, angle=0.6)
                                ),
                                mass=0.7,
                                center_of_mass=serial_types.point(x=0.1, y=-0.05),
                                inertia=0.01,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(
                                    origin=serial_types.pose(x=0.2, y=-0.1, angle=-0.4)
                                ),
                                mass=0.5,
                                center_of_mass=serial_types.point(x=0.2, y=0.06),
                                inertia=0.007,
                            ),
                        ]
                    ),
                    gravity=9.81,
                    time_step_size=0.002,
                    substep_count=1,
                ),
                fine := serial.chain_on_fixed_mount(
                    links=links, gravity=9.81, time_step_size=0.001, substep_count=1
                ),
                coarse_inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((500, 3))
                ),
                fine_inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((1000, 3))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.6, 0.15, -0.8]),
                    velocities=np.array([1.5, 0.4, -2.0]),
                ),
                energy_drift := serial.energy_drift,
            ),
        ]

    @backends.parametrize(
        [
            "coarse",
            "fine",
            "coarse_inputs",
            "fine_inputs",
            "initial_state",
            "energy_drift",
        ],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[ModelT, InputSequenceT, StateT](
        self,
        coarse: ModelT,
        fine: ModelT,
        coarse_inputs: InputSequenceT,
        fine_inputs: InputSequenceT,
        initial_state: StateT,
        energy_drift: serial.Drift[ModelT, InputSequenceT, StateT],
    ) -> None:
        assert energy_drift(
            fine, inputs=fine_inputs, initial_state=initial_state
        ) / energy_drift(
            coarse, inputs=coarse_inputs, initial_state=initial_state
        ) == approx(0.5, abs=0.1)


class test_that_momentum_drift_halves_when_time_step_halves:
    @staticmethod
    def cases(serial_types, serial) -> Sequence[tuple]:
        return [
            (
                coarse := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time_step_size=0.002,
                    substep_count=1,
                ),
                fine := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time_step_size=0.001,
                    substep_count=1,
                ),
                coarse_inputs := serial_types.control_input_sequence.create(
                    efforts=np.tile([0.0, 2.0, -1.0, 0.5], (500, 1)),
                ),
                fine_inputs := serial_types.control_input_sequence.create(
                    efforts=np.tile([0.0, 2.0, -1.0, 0.5], (1000, 1)),
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 1.0, -0.5, 0.3]),
                    velocities=np.array([0.5, 1.0, -2.0, 0.0]),
                ),
                momentum_drift := serial.momentum_drift,
            ),
        ]

    @backends.parametrize(
        [
            "coarse",
            "fine",
            "coarse_inputs",
            "fine_inputs",
            "initial_state",
            "momentum_drift",
        ],
        numpy=cases(serial_types=types.numpy.serial, serial=serial.numpy),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial, serial=serial.jax),
    )
    def test[ModelT, InputSequenceT, StateT](
        self,
        coarse: ModelT,
        fine: ModelT,
        coarse_inputs: InputSequenceT,
        fine_inputs: InputSequenceT,
        initial_state: StateT,
        momentum_drift: serial.Drift[ModelT, InputSequenceT, StateT],
    ) -> None:
        assert momentum_drift(
            fine, inputs=fine_inputs, initial_state=initial_state
        ) / momentum_drift(
            coarse, inputs=coarse_inputs, initial_state=initial_state
        ) == approx(0.5, abs=0.1)


class test_that_energy_metric_reports_energy_of_collected_states:
    @staticmethod
    def cases(serial_types, serial, collectors) -> Sequence[tuple]:
        return [
            (
                registry := metrics.registry(
                    metric := metrics.energy(
                        model=serial.chain_on_rail(
                            links=[
                                serial_types.link.create(
                                    joint=serial_types.joint.revolute(),
                                    mass=(mass := 2.0),
                                    center_of_mass=serial_types.point(
                                        x=(center_of_mass := 0.5)
                                    ),
                                    inertia=0.1,
                                )
                            ],
                            cart_mass=3.0,
                            gravity=(gravity := 10.0),
                            time_step_size=0.01,
                            substep_count=1,
                        )
                    ),
                    collectors=collectors.registry(
                        mppi := collectors.states.decorating(
                            stubs.Mppi.create(),
                            transformer=serial_types.state_sequence.of_states,
                        ),
                    ),
                ),
                metric,
                mppi,
                nominal_input := serial_types.control_input_sequence.create(
                    efforts=np.zeros((1, 2))
                ),
                states := [
                    serial_types.state.create(
                        positions=np.array([0.0, upright := np.pi / 2]),
                        velocities=np.array([0.0, 0.0]),
                    ),
                    serial_types.state.create(
                        positions=np.array([0.0, horizontal := 0.0]),
                        velocities=np.array([0.0, 0.0]),
                    ),
                ],
                # m g c when upright, zero when horizontal
                expected_potential := np.array([mass * gravity * center_of_mass, 0.0]),
                expected_total := expected_potential,
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "metric",
            "mppi",
            "nominal_input",
            "states",
            "expected_potential",
            "expected_total",
        ],
        numpy=cases(
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            collectors=collectors.numpy,
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial,
            serial=serial.jax,
            collectors=collectors.jax,
        ),
    )
    def test[StateT, InputSequenceT, StateBatchT](
        self,
        registry: MetricRegistry,
        metric: EnergyMetric[StateBatchT],
        mppi: Mppi[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        states: Sequence[StateT],
        expected_potential: Array,
        expected_total: Array,
    ) -> None:
        for state in states:
            mppi.step(temperature=1.0, nominal_input=nominal_input, initial_state=state)

        result = registry.get(metric)

        assert np.allclose(result.potential, expected_potential, atol=1e-6)
        assert np.allclose(result.total, expected_total, atol=1e-6)


class test_that_momentum_metric_reports_momentum_of_collected_states:
    @staticmethod
    def cases(serial_types, serial, collectors) -> Sequence[tuple]:
        return [
            (
                registry := metrics.registry(
                    metric := metrics.momentum(
                        model=serial.chain_on_rail(
                            links=[
                                serial_types.link.create(
                                    joint=serial_types.joint.revolute(),
                                    mass=(link_mass := 2.0),
                                    center_of_mass=serial_types.point(x=0.5),
                                    inertia=0.1,
                                )
                            ],
                            cart_mass=(cart_mass := 3.0),
                            gravity=10.0,
                            time_step_size=0.01,
                            substep_count=1,
                        )
                    ),
                    collectors=collectors.registry(
                        mppi := collectors.states.decorating(
                            stubs.Mppi.create(),
                            transformer=serial_types.state_sequence.of_states,
                        ),
                    ),
                ),
                metric,
                mppi,
                nominal_input := serial_types.control_input_sequence.create(
                    efforts=np.zeros((1, 2))
                ),
                states := [
                    serial_types.state.create(
                        positions=np.array([0.0, 0.0]),
                        velocities=np.array([first_velocity := 2.0, 0.0]),
                    ),
                    serial_types.state.create(
                        positions=np.array([0.0, 0.0]),
                        velocities=np.array([second_velocity := -1.0, 0.0]),
                    ),
                ],
                # (M + m) v for each state
                expected_horizontal := (cart_mass + link_mass)
                * np.array([first_velocity, second_velocity]),
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "metric",
            "mppi",
            "nominal_input",
            "states",
            "expected_horizontal",
        ],
        numpy=cases(
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            collectors=collectors.numpy,
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial,
            serial=serial.jax,
            collectors=collectors.jax,
        ),
    )
    def test[StateT, InputSequenceT, StateBatchT](
        self,
        registry: MetricRegistry,
        metric: MomentumMetric[StateBatchT],
        mppi: Mppi[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        states: Sequence[StateT],
        expected_horizontal: Array,
    ) -> None:
        for state in states:
            mppi.step(temperature=1.0, nominal_input=nominal_input, initial_state=state)

        result = registry.get(metric)

        assert np.allclose(result.horizontal, expected_horizontal)


class test_that_split_chain_reproduces_full_chain:
    @staticmethod
    def cases(create_serial, serial_types, serial) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                full := serial.chain_on_rail(
                    links=(links := serial.triple_pendulum_links()),
                    cart_mass=(cart_mass := 3.0),
                    gravity=(gravity := 9.81),
                    time_step_size=(time_step_size := 0.01),
                    substep_count=1,
                ),
                lower_body_with_tip_wrench := (
                    lambda wrenches: serial.lower_body(
                        links=links[:1],
                        cart_mass=cart_mass,
                        # The upper arm receives the reaction to the elbow wrench
                        tip_wrench=create_serial.provider.stored_tip_wrench(
                            serial_types.wrench_sequence.create(
                                force_x=-wrenches.force_x(),
                                force_y=-wrenches.force_y(),
                                moment=-wrenches.moment(),
                            )
                        ),
                        tip_point=serial_types.point(
                            x=links[1].joint.origin.x, y=links[1].joint.origin.y
                        ),
                        gravity=gravity,
                        time_step_size=time_step_size,
                        substep_count=1,
                    )
                ),
                upper_body_with_mount_motion := (
                    lambda mount_motion: serial.upper_body(
                        links=links[1:],
                        mount_motion=create_serial.provider.stored_motion(mount_motion),
                        gravity=gravity,
                        time_step_size=time_step_size,
                        substep_count=1,
                    )
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=(
                        efforts := rng.normal(scale=[5.0, 3.0, 2.0, 1.0], size=(50, 4))
                    ),
                ),
                lower_inputs := serial_types.control_input_sequence.create(
                    efforts=efforts[:, :2]
                ),
                upper_inputs := serial_types.control_input_sequence.create(
                    efforts=efforts[:, 2:]
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.2, 0.9, -0.4, 0.6]),
                    velocities=np.array([0.1, -0.3, 0.8, 0.0]),
                ),
                lower_initial_state := serial_types.state.create(
                    positions=np.array([0.2, 0.9]), velocities=np.array([0.1, -0.3])
                ),
                upper_initial_state := serial_types.state.create(
                    positions=np.array([-0.4, 0.6]), velocities=np.array([0.8, 0.0])
                ),
            ),
        ]

    @backends.parametrize(
        [
            "full",
            "lower_body_with_tip_wrench",
            "upper_body_with_mount_motion",
            "inputs",
            "lower_inputs",
            "upper_inputs",
            "initial_state",
            "lower_initial_state",
            "upper_initial_state",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
        ),
    )
    def test[
        StateT,
        StateSequenceT: StateSequence,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT,
        WrenchSequenceT: WrenchSequence,
    ](
        self,
        full: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        lower_body_with_tip_wrench: Callable[
            [WrenchSequenceT],
            DynamicalModel[
                StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
            ],
        ],
        upper_body_with_mount_motion: Callable[
            [MotionT],
            DynamicalModel[
                StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
            ],
        ],
        inputs: InputSequenceT,
        lower_inputs: InputSequenceT,
        upper_inputs: InputSequenceT,
        initial_state: StateT,
        lower_initial_state: StateT,
        upper_initial_state: StateT,
    ) -> None:
        full_states = full.forward(inputs, initial_state)
        lower = lower_body_with_tip_wrench(
            full.joint_wrenches(inputs, initial_state, joint=2)
        )
        upper = upper_body_with_mount_motion(full.motion(inputs, initial_state, link=2))

        lower_states = lower.forward(lower_inputs, lower_initial_state)
        upper_states = upper.forward(upper_inputs, upper_initial_state)

        for name, expected, actual in [
            (
                "cart and shoulder",
                full_states.positions()[:, :2],
                lower_states.positions(),
            ),
            (
                "elbow and wrist",
                full_states.positions()[:, 2:],
                upper_states.positions(),
            ),
            (
                "elbow and wrist velocities",
                full_states.velocities()[:, 2:],
                upper_states.velocities(),
            ),
        ]:
            assert np.allclose(actual, expected, atol=1e-4), name


class test_that_most_recently_stored_tip_wrench_is_used_in_planner_steps:
    @staticmethod
    def cases(create_serial, serial_types, serial, data) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                stored := create_serial.provider.stored_tip_wrench(
                    serial_types.wrench_sequence.create(
                        force_x=np.zeros(horizon := 10),
                        force_y=np.zeros(horizon),
                        moment=np.zeros(horizon),
                    )
                ),
                replacement := serial_types.wrench_sequence.create(
                    force_x=np.full(horizon, 5.0),
                    force_y=np.full(horizon, -40.0),
                    moment=np.full(horizon, 2.0),
                ),
                planner_with_stored := serial.planner(
                    serial.lower_body(
                        links=serial.triple_pendulum_links()[:1],
                        cart_mass=3.0,
                        tip_wrench=stored,
                        tip_point=serial_types.point(x=(tip_x := 0.6)),
                        gravity=9.81,
                        time_step_size=0.05,
                        substep_count=5,
                    ),
                    samples=(
                        samples := data.control_input_batch(
                            rng.normal(scale=5.0, size=(horizon, 2, 16))
                        )
                    ),
                    nominal_input=(
                        nominal_input := serial_types.control_input_sequence.create(
                            efforts=np.zeros((horizon, 2)),
                        )
                    ),
                ),
                planner_with_replacement := serial.planner(
                    serial.lower_body(
                        links=serial.triple_pendulum_links()[:1],
                        cart_mass=3.0,
                        tip_wrench=create_serial.provider.stored_tip_wrench(
                            replacement
                        ),
                        tip_point=serial_types.point(x=tip_x),
                        gravity=9.81,
                        time_step_size=0.05,
                        substep_count=5,
                    ),
                    samples=samples,
                    nominal_input=nominal_input,
                ),
                nominal_input,
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 0.5]), velocities=np.array([0.0, 0.0])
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
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            data=data.jax,
        ),
    )
    def test[ProvidedT, StateT, InputSequenceT](
        self,
        stored: types.serial.StoredTipWrench[ProvidedT],
        replacement: ProvidedT,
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


class test_that_most_recently_stored_mount_motion_is_used_in_planner_steps:
    @staticmethod
    def cases(create_serial, serial_types, serial, data) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                stored := create_serial.provider.stored_motion(
                    serial.resting_motion(horizon=(horizon := 10))
                ),
                replacement := serial_types.motion.create(
                    x=0.3,
                    y=0.6,
                    heading=0.4,
                    velocity_x=0.2,
                    velocity_y=0.0,
                    angular_velocity=-0.5,
                    acceleration_x=np.full(horizon, 4.0),
                    acceleration_y=np.full(horizon, -2.0),
                    angular_acceleration=np.full(horizon, 3.0),
                ),
                planner_with_stored := serial.planner(
                    serial.upper_body(
                        links=serial.triple_pendulum_links()[1:],
                        mount_motion=stored,
                        gravity=9.81,
                        time_step_size=0.05,
                        substep_count=5,
                    ),
                    samples=(
                        samples := data.control_input_batch(
                            rng.normal(scale=0.05, size=(horizon, 2, 16))
                        )
                    ),
                    nominal_input=(
                        nominal_input := serial_types.control_input_sequence.create(
                            efforts=np.zeros((horizon, 2))
                        )
                    ),
                ),
                planner_with_replacement := serial.planner(
                    serial.upper_body(
                        links=serial.triple_pendulum_links()[1:],
                        mount_motion=create_serial.provider.stored_motion(replacement),
                        gravity=9.81,
                        time_step_size=0.05,
                        substep_count=5,
                    ),
                    samples=samples,
                    nominal_input=nominal_input,
                ),
                nominal_input,
                initial_state := serial_types.state.create(
                    positions=np.array([-1.0, 0.5]), velocities=np.array([0.0, 0.0])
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
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            data=data.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            data=data.jax,
        ),
    )
    def test[ProvidedT, StateT, InputSequenceT](
        self,
        stored: types.serial.StoredMotion[ProvidedT],
        replacement: ProvidedT,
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
