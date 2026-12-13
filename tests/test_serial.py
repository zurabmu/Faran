from typing import Sequence
from dataclasses import replace

from faran import (
    model as create_model,
    models,
    metrics,
    collectors,
    trajectory,
    types,
    DynamicalModel,
    Mppi,
    MetricRegistry,
    EnergyMetric,
    MomentumMetric,
    PlanarAmplitude,
    PlanarPoint,
    PlanarPose,
    PlanarPoseReference,
    PlanarVelocity,
)
from faran.types import (
    EnergyModel,
    MomentumModel,
    Energy,
    PlanarMomentum,
)

from numtypes import Array

import numpy as np
from pytest import approx
from pytest_subtests import SubTests

from tests.dsl import mppi as data, stubs, backends, serial

type State = types.serial.State
type StateSequence = types.serial.StateSequence
type ControlInputSequence = types.serial.ControlInputSequence
type WrenchSequence = types.serial.WrenchSequence
type Motion = models.NumPySerialMotion | models.JaxSerialMotion
type SplitDescription = (
    models.NumPySerialSplitDescription | models.JaxSerialSplitDescription
)
type Motion = models.NumPySerialMotion | models.JaxSerialMotion


class test_that_joint_order_is_retained_in_state:
    @staticmethod
    def cases(serial_types) -> Sequence[tuple]:
        return [
            (
                state := serial_types.state.create(
                    # One per joint, starting with the joint on the mount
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


class test_that_constant_wrench_sequence_has_the_given_wrench_at_every_time_step:
    @staticmethod
    def cases(serial_types) -> Sequence[tuple]:
        return [
            (
                sequence := serial_types.wrench_sequence.constant(
                    horizon=3,
                    force_x=(force_x := 2.0),
                    force_y=(force_y := -3.0),
                    moment=(moment := 0.5),
                ),
                expected_force_x := np.array([force_x, force_x, force_x]),
                expected_force_y := np.array([force_y, force_y, force_y]),
                expected_moment := np.array([moment, moment, moment]),
            ),
        ]

    @backends.parametrize(
        ["sequence", "expected_force_x", "expected_force_y", "expected_moment"],
        numpy=cases(serial_types=types.numpy.serial),
        jax=lambda cases=cases: cases(serial_types=types.jax.serial),
    )
    def test(
        self,
        sequence: WrenchSequence,
        expected_force_x: Array,
        expected_force_y: Array,
        expected_moment: Array,
    ) -> None:
        assert np.array_equal(sequence.force_x(), expected_force_x)
        assert np.array_equal(sequence.force_y(), expected_force_y)
        assert np.array_equal(sequence.moment(), expected_moment)


class test_that_revolute_joint_turns_link_about_its_origin:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=1.0,
                            # Relative to the link's own frame
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.1,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                # Pose of the joint in the frame of the previous link
                                origin=serial_types.pose.of(
                                    x=(origin_x := 1.0),
                                    y=(origin_y := 0.5),
                                    angle=(origin_angle := np.pi / 4),
                                )
                            ),
                            mass=1.0,
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.1,
                        ),
                    ],
                    # Pulls along -y
                    gravity=9.81,
                    time=types.time(step_size=0.01),
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array(
                                [
                                    # Each joint angle is relative to the previous link
                                    previous_angle := np.pi / 2,
                                    joint_angle := 0.3,
                                ]
                            ),
                            velocities=np.array([0.0, 0.0]),
                        )
                    ]
                ).batched(),
                # Link 0 is the mount, so link 2 is the second link
                link := 2,
                # The previous link turns the origin (x, y) a quarter turn to (-y, x)
                expected_x := -origin_y,
                expected_y := origin_x,
                expected_angle := previous_angle + origin_angle + joint_angle,
            ),
        ]

    @backends.parametrize(
        ["model", "states", "link", "expected_x", "expected_y", "expected_angle"],
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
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
        states: StateBatchT,
        link: int,
        expected_x: float,
        expected_y: float,
        expected_angle: float,
    ) -> None:
        pose = model.pose(states, link=link)

        assert np.allclose(pose.x(), expected_x)
        assert np.allclose(pose.y(), expected_y)
        assert np.allclose(pose.angle(), expected_angle)


class test_that_prismatic_joint_slides_link_along_its_x_axis:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=1.0,
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.1,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                origin=serial_types.pose.of(
                                    x=(origin_x := 1.0),
                                    y=(origin_y := 0.5),
                                    angle=(origin_angle := np.pi / 2),
                                )
                            ),
                            mass=1.0,
                        ),
                    ],
                    gravity=9.81,
                    time=types.time(step_size=0.01),
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array(
                                [previous_angle := np.pi / 2, distance := 0.3]
                            ),
                            velocities=np.array([0.0, 0.0]),
                        )
                    ]
                ).batched(),
                # Link 0 is the mount, so link 2 is the second link
                link := 2,
                # The origin turns to (-y, x), and the link's x axis points along -x
                expected_x := -origin_y - distance,
                expected_y := origin_x,
                expected_angle := previous_angle + origin_angle,
            ),
        ]

    @backends.parametrize(
        ["model", "states", "link", "expected_x", "expected_y", "expected_angle"],
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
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
        states: StateBatchT,
        link: int,
        expected_x: float,
        expected_y: float,
        expected_angle: float,
    ) -> None:
        pose = model.pose(states, link=link)

        assert np.allclose(pose.x(), expected_x)
        assert np.allclose(pose.y(), expected_y)
        assert np.allclose(pose.angle(), expected_angle)


class test_that_energy_of_chain_matches_analytically_computed_values:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        return [
            # Resting upright link on a rail
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point.of(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=0.1,
                        )
                    ],
                    cart_mass=3.0,
                    gravity=(gravity := 10.0),
                    time=types.time(step_size=0.01),
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array(
                                [cart_position := 0.0, upright := np.pi / 2]
                            ),
                            velocities=np.array([0.0, 0.0]),
                        )
                    ]
                ).batched(),
                expected_kinetic := np.array([[0.0]]),
                # m g c, with the center of mass at height c above the joint
                expected_potential := np.array([[mass * gravity * center_of_mass]]),
            ),
            # Horizontal link with a raised center of mass
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point.of(y=(height := 0.5)),
                            inertia=0.1,
                        )
                    ],
                    gravity=(gravity := 10.0),
                    time=types.time(step_size=0.01),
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
                expected_kinetic := np.array([[0.0]]),
                # m g h
                expected_potential := np.array([[mass * gravity * height]]),
            ),
            # Spinning link on a resting cart
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point.of(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=(inertia := 0.1),
                        )
                    ],
                    cart_mass=3.0,
                    gravity=10.0,
                    time=types.time(step_size=0.01),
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
                expected_kinetic := np.array(
                    [[0.5 * (inertia + mass * center_of_mass**2) * angular_velocity**2]]
                ),
                expected_potential := np.array([[0.0]]),
            ),
            # Moving cart with a massless link
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=0.0,
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.0,
                        )
                    ],
                    cart_mass=(cart_mass := 3.0),
                    gravity=10.0,
                    time=types.time(step_size=0.01),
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
                expected_kinetic := np.array([[0.5 * cart_mass * cart_velocity**2]]),
                expected_potential := np.array([[0.0]]),
            ),
            # Outer link carried by a turning inner joint
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=0.0,
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.0,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose.of(x=(inner_length := 1.0))
                            ),
                            mass=(outer_mass := 2.0),
                            inertia=0.0,
                        ),
                    ],
                    gravity=10.0,
                    time=types.time(step_size=0.01),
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
                expected_kinetic := np.array(
                    [[0.5 * outer_mass * (inner_length * inner_angular_velocity) ** 2]]
                ),
                expected_potential := np.array([[0.0]]),
            ),
            # Link carried by a moving mount
            (
                model := serial.upper_body(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.1,
                        )
                    ],
                    mount_motion=create_serial.mount.motion.external(
                        serial_types.motion.create(
                            velocity=serial_types.velocity.of(x=(mount_speed := 1.0)),
                            accelerations=serial_types.acceleration_sequence.create(
                                x=np.zeros(1), y=np.zeros(1), angular=np.zeros(1)
                            ),
                        )
                    ),
                    gravity=10.0,
                    time=types.time(step_size=0.01),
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
                expected_potential := np.array([[0.0]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_kinetic", "expected_potential"],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
        ),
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
        assert np.allclose(energy.potential(), expected_potential, atol=1e-6)
        assert np.allclose(
            energy.total(), expected_kinetic + expected_potential, atol=1e-6
        )


class test_that_momentum_of_chain_matches_analytically_computed_values:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            # Resting link on a moving cart
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(link_mass := 2.0),
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.1,
                        )
                    ],
                    cart_mass=(cart_mass := 3.0),
                    gravity=10.0,
                    time=types.time(step_size=0.01),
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
                expected_x := np.array([[(cart_mass + link_mass) * cart_velocity]]),
                expected_y := np.array([[0.0]]),
            ),
            # Upright link turning counterclockwise
            (
                model := serial.chain_on_rail(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 2.0),
                            center_of_mass=serial_types.point.of(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=0.1,
                        )
                    ],
                    cart_mass=3.0,
                    gravity=10.0,
                    time=types.time(step_size=0.01),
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
                expected_x := np.array([[-mass * center_of_mass * angular_velocity]]),
                expected_y := np.array([[0.0]]),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "expected_x", "expected_y"],
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
        ),
    )
    def test[StateBatchT](
        self,
        model: MomentumModel[StateBatchT],
        states: StateBatchT,
        expected_x: Array,
        expected_y: Array,
    ) -> None:
        momentum = model.momentum(states)

        assert np.allclose(momentum.x(), expected_x, atol=1e-6)
        assert np.allclose(momentum.y(), expected_y, atol=1e-6)


class test_that_simulating_individual_steps_matches_horizon_simulation:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                model := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.02),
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
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
        ),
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
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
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
                            center_of_mass=serial_types.point.of(x=0.3),
                            inertia=0.036,
                        ),
                    ],
                    tip=create_serial.tip.none(),
                    gravity=9.81,
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time=types.time(step_size=0.01), substep_count=2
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
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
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


class test_that_chain_is_held_at_rest_by_efforts_that_balance_gravity_and_tip_forces:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        return [
            # Horizontal chain held by joint torques that balance gravity
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(inner_mass := 0.8),
                            center_of_mass=serial_types.point.of(
                                x=(inner_center_of_mass := 0.25)
                            ),
                            inertia=0.017,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose.of(x=(inner_length := 0.5))
                            ),
                            mass=(outer_mass := 0.4),
                            center_of_mass=serial_types.point.of(
                                x=(outer_center_of_mass := 0.15)
                            ),
                            inertia=0.003,
                        ),
                    ],
                    gravity=(gravity := 9.81),
                    time=types.time(step_size=0.01),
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
                        (horizon := 50, 1),
                    ),
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0, 0.0]), velocities=np.array([0.0, 0.0])
                ),
                expected_positions := np.zeros((horizon, 2)),
                expected_velocities := np.zeros((horizon, 2)),
            ),
            # Vertical sliding link held by a force equal to its weight
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.fixed(),
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                origin=serial_types.pose.of(
                                    angle=(vertical := np.pi / 2)
                                )
                            ),
                            mass=(mass := 2.0),
                        )
                    ],
                    tip=create_serial.tip.none(),
                    gravity=(gravity := 9.81),
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time=types.time(step_size=0.01), substep_count=4
                    ),
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.full((horizon := 50, 1), weight := mass * gravity)
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_positions := np.zeros((horizon, 1)),
                expected_velocities := np.zeros((horizon, 1)),
            ),
            # Link held by a torque that balances the moment of a tip force
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.fixed(),
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=1.0,
                            center_of_mass=serial_types.point.of(x=0.5),
                            inertia=0.1,
                        )
                    ],
                    tip=create_serial.tip.provided(
                        wrench=create_serial.tip.wrench.external(
                            serial_types.wrench_sequence.constant(
                                horizon=(horizon := 50),
                                force_x=(force_x := 2.0),
                                force_y=(force_y := -3.0),
                                moment=0.0,
                            )
                        ),
                        # Relative to the last link's frame
                        point=serial_types.point.of(
                            x=(point_x := 0.8), y=(point_y := 0.2)
                        ),
                    ),
                    gravity=0.0,
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time=types.time(step_size=0.01), substep_count=4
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
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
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


class test_that_mount_wrench_of_hanging_chain_at_rest_is_weight_of_chain:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(inner_mass := 0.8),
                            center_of_mass=serial_types.point.of(x=0.25),
                            inertia=0.017,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose.of(x=0.5)
                            ),
                            mass=(outer_mass := 0.4),
                            center_of_mass=serial_types.point.of(x=0.15),
                            inertia=0.003,
                        ),
                    ],
                    gravity=(gravity := 9.81),
                    time=types.time(step_size=0.01),
                    substep_count=4,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon := 5, 2))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([hanging := -np.pi / 2, 0.0]),
                    velocities=np.array([0.0, 0.0]),
                ),
                expected_force_x := 0.0,
                # The total weight (m₁ + m₂) g, pointing down
                expected_force_y := -(inner_mass + outer_mass) * gravity,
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
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
        ),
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


class test_that_moment_of_wrench_of_resting_cart_on_rail_is_taken_about_rail_origin:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(), mass=(mass := 3.0)
                        )
                    ],
                    gravity=(gravity := 9.81),
                    time=types.time(step_size=0.01),
                    substep_count=4,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon := 5, 1))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([distance := 2.0]), velocities=np.array([0.0])
                ),
                expected_force_x := 0.0,
                # The cart presses on the rail with its weight m g, at a distance d from
                # the origin of the rail
                expected_force_y := -mass * gravity,
                expected_moment := -distance * mass * gravity,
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
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
        ),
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


class test_that_equilibrium_inputs_hold_a_chain_at_rest:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links(),
                    mount_motion=create_serial.mount.motion.external(
                        serial_types.motion.create(
                            pose=serial_types.pose.of(angle=0.4),
                            velocity=serial_types.velocity.of(x=1.0),
                            accelerations=serial_types.acceleration_sequence.create(
                                x=np.full(horizon := 20, 2.0),
                                y=np.full(horizon, -1.0),
                                angular=np.zeros(horizon),
                            ),
                        )
                    ),
                    gravity=9.81,
                    time=types.time(step_size=0.01),
                    substep_count=4,
                ),
                state := serial_types.state.create(
                    positions=np.array([0.3, -0.8, 1.1]), velocities=np.zeros(3)
                ),
                horizon,
            ),
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.fixed(),
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                origin=serial_types.pose.of(angle=0.5)
                            ),
                            mass=3.0,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=2.0,
                            center_of_mass=serial_types.point.of(x=0.3),
                            inertia=0.05,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.prismatic(
                                origin=serial_types.pose.of(x=0.6, angle=0.3)
                            ),
                            mass=1.0,
                            center_of_mass=serial_types.point.of(x=0.2),
                            inertia=0.02,
                        ),
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(
                                origin=serial_types.pose.of(x=0.4)
                            ),
                            mass=0.5,
                            center_of_mass=serial_types.point.of(x=0.15),
                            inertia=0.01,
                        ),
                    ],
                    tip=create_serial.tip.provided(
                        wrench=create_serial.tip.wrench.external(
                            serial_types.wrench_sequence.create(
                                force_x=np.array([3.0, -2.0, 1.0]),
                                force_y=np.array([-4.0, -6.0, -1.0]),
                                moment=np.array([0.5, 0.0, -0.5]),
                            )
                        ),
                        point=serial_types.point.of(x=0.3),
                    ),
                    gravity=9.81,
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time=types.time(step_size=0.01), substep_count=4
                    ),
                ),
                state := serial_types.state.create(
                    positions=np.array([0.2, 0.4, 0.1, -0.6]), velocities=np.zeros(4)
                ),
                horizon := 3,
            ),
        ]

    @backends.parametrize(
        ["model", "state", "horizon"],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
        ),
    )
    def test[
        StateT: State,
        StateSequenceT: StateSequence,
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
        state: StateT,
        horizon: int,
    ) -> None:
        states = model.forward(model.equilibrium_inputs(state, horizon=horizon), state)

        assert np.allclose(states.positions(), state.positions(), atol=1e-4)
        assert np.allclose(states.velocities(), 0.0, atol=1e-4)


class test_that_single_link_swings_with_physical_pendulum_period_when_angle_is_small:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.chain_on_fixed_mount(
                    links=[
                        serial_types.link.create(
                            joint=serial_types.joint.revolute(),
                            mass=(mass := 1.0),
                            center_of_mass=serial_types.point.of(
                                x=(center_of_mass := 0.5)
                            ),
                            inertia=(inertia := 1 / 12),
                        )
                    ],
                    gravity=(gravity := 9.81),
                    time=types.time(step_size=(time_step_size := 0.001)),
                    substep_count=1,
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon := 2000, 1))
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
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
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
        period_steps: int,
        expected_angle_after_half_period: float,
        expected_angle_after_period: float,
    ) -> None:
        angles = np.asarray(model.forward(inputs, initial_state).positions())[:, 0]

        assert angles[period_steps // 2 - 1] == approx(
            expected_angle_after_half_period, abs=5e-4
        )
        assert angles[period_steps - 1] == approx(expected_angle_after_period, abs=5e-4)


class test_that_mount_pose_follows_mount_motion:
    @staticmethod
    def cases(create_serial, serial_types, serial, data, types) -> Sequence[tuple]:
        def uniformly_accelerated_positions(
            *, initial: float, velocity: float, acceleration: float
        ) -> Array:
            times = time_step_size * np.arange(1, horizon + 1)[:, None]

            return initial + velocity * times + 0.5 * acceleration * times**2

        return [
            # Mount with a constant acceleration
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links()[2:],
                    mount_motion=create_serial.mount.motion.external(
                        serial_types.motion.create(
                            pose=serial_types.pose.of(
                                x=(x := 1.0), y=(y := 2.0), angle=(angle := 0.5)
                            ),
                            velocity=serial_types.velocity.of(
                                x=(velocity_x := 0.5),
                                y=(velocity_y := -0.2),
                                angular=(angular_velocity := 0.1),
                            ),
                            # One acceleration per time step, constant within it
                            accelerations=serial_types.acceleration_sequence.create(
                                x=np.full(horizon := 1000, acceleration_x := 0.3),
                                y=np.full(horizon, acceleration_y := -0.4),
                                angular=np.full(horizon, angular_acceleration := 0.2),
                            ),
                        )
                    ),
                    gravity=9.81,
                    time=types.time(step_size=(time_step_size := 0.001)),
                    substep_count=1,
                ),
                inputs := data.control_input_batch(np.zeros((horizon, 1, 1))),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_x := uniformly_accelerated_positions(
                    initial=x, velocity=velocity_x, acceleration=acceleration_x
                ),
                expected_y := uniformly_accelerated_positions(
                    initial=y, velocity=velocity_y, acceleration=acceleration_y
                ),
                expected_angle := uniformly_accelerated_positions(
                    initial=angle,
                    velocity=angular_velocity,
                    acceleration=angular_acceleration,
                ),
            ),
            # Mount at rest at a pose
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links()[2:],
                    mount_motion=create_serial.mount.motion.external(
                        serial_types.motion.at_rest(
                            horizon=(horizon := 3),
                            pose=serial_types.pose.of(
                                x=(x := 0.3), y=(y := -0.6), angle=(angle := 0.4)
                            ),
                        )
                    ),
                    gravity=9.81,
                    time=types.time(step_size=0.1),
                    substep_count=1,
                ),
                inputs := data.control_input_batch(np.zeros((horizon, 1, 1))),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_x := np.full((horizon, 1), x),
                expected_y := np.full((horizon, 1), y),
                expected_angle := np.full((horizon, 1), angle),
            ),
            # Mount at rest at a pose, with the motion given at a point on the mount
            (
                model := create_serial.dynamical(
                    mount=create_serial.mount.moving(
                        motion=create_serial.mount.motion.external(
                            serial_types.motion.at_rest(
                                horizon=(horizon := 3),
                                pose=serial_types.pose.of(
                                    x=(x := 1.0),
                                    y=(y := 2.0),
                                    angle=(angle := np.pi / 2),
                                ),
                            )
                        ),
                        point=serial_types.point.of(
                            x=(point_x := 0.5), y=(point_y := 0.25)
                        ),
                    ),
                    links=serial.triple_pendulum_links()[2:],
                    tip=create_serial.tip.none(),
                    gravity=9.81,
                    integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                        time=types.time(step_size=0.1), substep_count=1
                    ),
                ),
                inputs := data.control_input_batch(np.zeros((horizon, 1, 1))),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                # The mount is turned by π/2, so the point is at (−point_y, point_x) from
                # the origin of the mount
                expected_x := np.full((horizon, 1), x + point_y),
                expected_y := np.full((horizon, 1), y - point_x),
                expected_angle := np.full((horizon, 1), angle),
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "inputs",
            "initial_state",
            "expected_x",
            "expected_y",
            "expected_angle",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            data=data.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            data=data.jax,
            types=types.jax,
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
        expected_angle: Array,
    ) -> None:
        states = model.simulate(inputs, initial_state)

        pose = model.pose(states, link=0)

        assert np.allclose(pose.x(), expected_x, atol=1e-3)
        assert np.allclose(pose.y(), expected_y, atol=1e-3)
        assert np.allclose(pose.angle(), expected_angle, atol=1e-3)


class test_that_a_chain_moves_the_same_when_equivalent_mount_motions_are_given_at_different_points:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        def chain_on_mount(*, motion, point):
            return create_serial.dynamical(
                mount=create_serial.mount.moving(
                    motion=create_serial.mount.motion.external(motion), point=point
                ),
                links=serial.triple_pendulum_links(),
                tip=create_serial.tip.none(),
                gravity=9.81,
                integration_scheme=create_serial.integration_scheme.semi_implicit_euler(
                    time=types.time(step_size=0.01), substep_count=1
                ),
            )

        return [
            (
                # The mount accelerates without turning
                at_origin := chain_on_mount(
                    motion=serial_types.motion.create(
                        pose=serial_types.pose.of(x=0.0, y=0.0, angle=np.pi / 2),
                        velocity=(
                            velocity := serial_types.velocity.of(
                                x=0.5, y=-0.2, angular=0.0
                            )
                        ),
                        accelerations=(
                            accelerations := serial_types.acceleration_sequence.create(
                                x=np.full(horizon := 10, 0.3),
                                y=np.full(horizon, -0.4),
                                angular=np.zeros(horizon),
                            )
                        ),
                    ),
                    point=serial_types.point.origin(),
                ),
                at_point := chain_on_mount(
                    point=serial_types.point.of(
                        x=(point_x := 0.5), y=(point_y := 0.25)
                    ),
                    motion=serial_types.motion.create(
                        # The mount is turned by π/2, so the point is at (−point_y, point_x)
                        pose=serial_types.pose.of(
                            x=-point_y, y=point_x, angle=np.pi / 2
                        ),
                        velocity=velocity,
                        accelerations=accelerations,
                    ),
                ),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.tile([2.0, -1.0, 0.5], (horizon, 1))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.3, -0.8, 1.1]),
                    velocities=np.array([0.5, -0.2, 0.4]),
                ),
                last_link := 3,
            ),
        ]

    @backends.parametrize(
        ["at_origin", "at_point", "inputs", "initial_state", "last_link"],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
        ),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT: Motion,
        WrenchSequenceT,
    ](
        self,
        at_origin: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        at_point: types.serial.Model[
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
        last_link: int,
        subtests: SubTests,
    ) -> None:
        with subtests.test("joint states"):
            assert np.allclose(
                at_point.forward(inputs, initial_state),
                at_origin.forward(inputs, initial_state),
                atol=1e-3,
            )

        with subtests.test("motion of the last link"):
            assert serial.check.motions_are_close(
                at_point.motion(inputs, initial_state, link=last_link),
                at_origin.motion(inputs, initial_state, link=last_link),
                atol=1e-3,
            )


class test_that_mount_follows_trajectory_from_latest_start_step:
    @staticmethod
    def cases(
        create_serial, serial_types, serial, trajectory, types
    ) -> Sequence[tuple]:
        return [
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links()[2:],
                    mount_motion=(
                        mount_motion := create_serial.mount.motion.following(
                            sinusoid := trajectory.planar.pose.sinusoid(
                                center=PlanarPose.of(x=0.4, y=0.3, angle=0.2),
                                amplitude=PlanarAmplitude.of(x=0.2, y=0.1, angle=0.2),
                                period=2.0,
                                phase=0.5,
                            ),
                            horizon=(horizon := 4),
                            time=(time := types.time(step_size=0.01)),
                        )
                    ),
                    gravity=9.81,
                    time=time,
                    substep_count=1,
                ),
                mount_motion,
                start_steps := (),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_start := sinusoid.query(np.array([0.0])),
                expected_step_ends := sinusoid.query(
                    np.array([0.01, 0.02, 0.03, 0.04])
                ),
            ),
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links()[2:],
                    mount_motion=(
                        mount_motion := create_serial.mount.motion.following(
                            sinusoid := trajectory.planar.pose.sinusoid(
                                center=PlanarPose.of(x=0.4, y=0.3, angle=0.2),
                                amplitude=PlanarAmplitude.of(x=0.2, y=0.1, angle=0.2),
                                period=2.0,
                                phase=0.5,
                            ),
                            horizon=(horizon := 4),
                            time=(time := types.time(step_size=0.01)),
                        )
                    ),
                    gravity=9.81,
                    time=time,
                    substep_count=1,
                ),
                mount_motion,
                start_steps := (200, 100),
                inputs := serial_types.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := serial_types.state.create(
                    positions=np.array([0.0]), velocities=np.array([0.0])
                ),
                expected_start := sinusoid.query(np.array([1.0])),
                expected_step_ends := sinusoid.query(
                    np.array([1.01, 1.02, 1.03, 1.04])
                ),
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "mount_motion",
            "start_steps",
            "inputs",
            "initial_state",
            "expected_start",
            "expected_step_ends",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            trajectory=trajectory.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            trajectory=trajectory.jax,
            types=types.jax,
        ),
    )
    def test[
        StateT,
        StateSequenceT,
        StateBatchT,
        InputSequenceT,
        InputBatchT,
        MotionT: Motion,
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
        mount_motion: types.serial.FollowingMountMotion[MotionT],
        start_steps: Sequence[int],
        inputs: InputSequenceT,
        initial_state: StateT,
        expected_start: PlanarPoseReference,
        expected_step_ends: PlanarPoseReference,
        subtests: SubTests,
    ) -> None:
        for step in start_steps:
            mount_motion.start_at(step=step)

        states = model.forward(inputs, initial_state)

        with subtests.test("velocity at the end of each time step"):
            assert np.allclose(
                model.velocity.sequence(states, link=0),
                expected_step_ends.velocities(),
            )

        with subtests.test("pose at the start of the horizon"):
            motion = model.motion(inputs, initial_state, link=0)

            assert np.allclose(
                [[motion.x, motion.y, motion.angle]], expected_start.poses()
            )

        with subtests.test("pose at the end of each time step"):
            # With one substep, the position at the end of a time step is the position
            # at the start plus 0.01 s times the velocity at the end. The position then
            # deviates from the trajectory by at most 0.01² · 0.2 π² / 2 ≈ 1e-4 per time
            # step, where 0.2 π² is the largest acceleration of the sinusoid.
            assert np.allclose(
                model.pose.sequence(states, link=0),
                expected_step_ends.poses(),
                atol=4e-4,
            )


class test_that_energy_drift_halves_when_time_step_halves_and_inputs_are_zero:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            # Chain on a rail
            (
                coarse := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.002),
                    substep_count=1,
                ),
                fine := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.001),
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
            # Chain with a sliding link
            (
                coarse := serial.chain_on_fixed_mount(
                    links=(
                        links := [
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(),
                                mass=1.0,
                                center_of_mass=serial_types.point.of(x=0.25),
                                inertia=0.02,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.prismatic(
                                    origin=serial_types.pose.of(x=0.5, angle=0.3)
                                ),
                                mass=0.7,
                                center_of_mass=serial_types.point.of(x=0.1),
                                inertia=0.01,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(
                                    origin=serial_types.pose.of(x=0.2)
                                ),
                                mass=0.5,
                                center_of_mass=serial_types.point.of(x=0.2),
                                inertia=0.007,
                            ),
                        ]
                    ),
                    gravity=9.81,
                    time=types.time(step_size=0.002),
                    substep_count=1,
                ),
                fine := serial.chain_on_fixed_mount(
                    links=links,
                    gravity=9.81,
                    time=types.time(step_size=0.001),
                    substep_count=1,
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
            # Chain with offset joints and centers of mass
            (
                coarse := serial.chain_on_fixed_mount(
                    links=(
                        links := [
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(
                                    origin=serial_types.pose.of(
                                        x=0.1, y=-0.05, angle=0.2
                                    )
                                ),
                                mass=1.0,
                                center_of_mass=serial_types.point.of(x=0.25, y=0.08),
                                inertia=0.02,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.prismatic(
                                    origin=serial_types.pose.of(x=0.5, y=0.1, angle=0.6)
                                ),
                                mass=0.7,
                                center_of_mass=serial_types.point.of(x=0.1, y=-0.05),
                                inertia=0.01,
                            ),
                            serial_types.link.create(
                                joint=serial_types.joint.revolute(
                                    origin=serial_types.pose.of(
                                        x=0.2, y=-0.1, angle=-0.4
                                    )
                                ),
                                mass=0.5,
                                center_of_mass=serial_types.point.of(x=0.2, y=0.06),
                                inertia=0.007,
                            ),
                        ]
                    ),
                    gravity=9.81,
                    time=types.time(step_size=0.002),
                    substep_count=1,
                ),
                fine := serial.chain_on_fixed_mount(
                    links=links,
                    gravity=9.81,
                    time=types.time(step_size=0.001),
                    substep_count=1,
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
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
        ),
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
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                coarse := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.002),
                    substep_count=1,
                ),
                fine := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.001),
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
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
        ),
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
    def cases(serial_types, serial, collectors, types) -> Sequence[tuple]:
        return [
            (
                registry := metrics.registry(
                    metric := metrics.energy(
                        model=serial.chain_on_rail(
                            links=[
                                serial_types.link.create(
                                    joint=serial_types.joint.revolute(),
                                    mass=(mass := 2.0),
                                    center_of_mass=serial_types.point.of(
                                        x=(center_of_mass := 0.5)
                                    ),
                                    inertia=0.1,
                                )
                            ],
                            cart_mass=3.0,
                            gravity=(gravity := 10.0),
                            time=types.time(step_size=0.01),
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
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial,
            serial=serial.jax,
            collectors=collectors.jax,
            types=types.jax,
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
            mppi.step(nominal_input=nominal_input, initial_state=state)

        result = registry.get(metric)

        assert np.allclose(result.potential, expected_potential, atol=1e-6)
        assert np.allclose(result.total, expected_total, atol=1e-6)


class test_that_momentum_metric_reports_momentum_of_collected_states:
    @staticmethod
    def cases(serial_types, serial, collectors, types) -> Sequence[tuple]:
        return [
            (
                registry := metrics.registry(
                    metric := metrics.momentum(
                        model=serial.chain_on_rail(
                            links=[
                                serial_types.link.create(
                                    joint=serial_types.joint.revolute(),
                                    mass=(link_mass := 2.0),
                                    center_of_mass=serial_types.point.of(x=0.5),
                                    inertia=0.1,
                                )
                            ],
                            cart_mass=(cart_mass := 3.0),
                            gravity=10.0,
                            time=types.time(step_size=0.01),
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
                expected_x := (cart_mass + link_mass)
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
            "expected_x",
        ],
        numpy=cases(
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            collectors=collectors.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial,
            serial=serial.jax,
            collectors=collectors.jax,
            types=types.jax,
        ),
    )
    def test[StateT, InputSequenceT, StateBatchT](
        self,
        registry: MetricRegistry,
        metric: MomentumMetric[StateBatchT],
        mppi: Mppi[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        states: Sequence[StateT],
        expected_x: Array,
    ) -> None:
        for state in states:
            mppi.step(nominal_input=nominal_input, initial_state=state)

        result = registry.get(metric)

        assert np.allclose(result.x, expected_x)


class test_that_split_chain_reproduces_full_chain:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        def motion_at_link_origin(full, inputs, initial_state, *, joint: int):
            # Link 0 is the mount, so joint k is mounted on link k
            return full.motion(inputs, initial_state, link=joint)

        def motion_at_joint_origin(full, inputs, initial_state, *, joint: int):
            link = full.motion(inputs, initial_state, link=joint)

            # The origin of revolute joint k is the origin of the frame of link k + 1,
            # and the angle of the motion is the angle of link k
            return replace(
                full.motion(inputs, initial_state, link=joint + 1),
                angle=link.angle,
                angular_velocity=link.angular_velocity,
                angular_acceleration=link.angular_acceleration,
            )

        rng = np.random.default_rng(seed=0)

        return [
            (
                full := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.01),
                    substep_count=1,
                ),
                # Joint 0 moves the cart, so the subchains are the cart with the first
                # link, the second link and the third link
                split_joints := (2, 3),
                inputs := serial_types.control_input_sequence.create(
                    efforts=(
                        efforts := rng.normal(
                            scale=[5.0, 3.0, 2.0, 1.0], size=(horizon := 50, 4)
                        )
                    ),
                ),
                subchain_joints := [slice(0, 2), slice(2, 3), slice(3, 4)],
                subchain_inputs := [
                    serial_types.control_input_sequence.create(
                        efforts=efforts[:, joints]
                    )
                    for joints in subchain_joints
                ],
                initial_state := serial_types.state.create(
                    positions=np.array([0.2, 0.9, -0.4, 0.6]),
                    velocities=np.array([0.1, -0.3, 0.8, 0.0]),
                ),
                tip_wrenches := [
                    create_serial.tip.wrench.external(
                        serial_types.wrench_sequence.constant(horizon=horizon)
                    )
                    for _ in split_joints
                ],
                mount_motions := [
                    create_serial.mount.motion.external(
                        serial_types.motion.at_rest(horizon=horizon)
                    )
                    for _ in split_joints
                ],
                descriptions := [
                    create_serial.split.at(
                        joint=joint,
                        tip_wrench=tip_wrench,
                        mount_motion=mount_motion,
                        mount_point=mount_point,
                    )
                    for joint, tip_wrench, mount_motion, mount_point in zip(
                        split_joints, tip_wrenches, mount_motions, mount_points
                    )
                ],
                motion_at_mount_point,
            )
            for mount_points, motion_at_mount_point in [
                (
                    (serial_types.point.origin(), serial_types.point.origin()),
                    motion_at_link_origin,
                ),
                (
                    # The origins of joints 2 and 3, in the frames of links 2 and 3
                    (serial_types.point.of(x=0.6), serial_types.point.of(x=0.5)),
                    motion_at_joint_origin,
                ),
            ]
        ]

    @backends.parametrize(
        [
            "full",
            "split_joints",
            "inputs",
            "subchain_joints",
            "subchain_inputs",
            "initial_state",
            "tip_wrenches",
            "mount_motions",
            "descriptions",
            "motion_at_mount_point",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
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
        split_joints: tuple[int, ...],
        inputs: InputSequenceT,
        subchain_joints: Sequence[slice],
        subchain_inputs: Sequence[InputSequenceT],
        initial_state: StateT,
        tip_wrenches: Sequence[types.serial.ExternalTipWrench[WrenchSequenceT]],
        mount_motions: Sequence[types.serial.ExternalMountMotion[MotionT]],
        descriptions: Sequence[SplitDescription],
        motion_at_mount_point: serial.MotionAtMountPoint[
            types.serial.Model[
                StateT,
                StateSequenceT,
                StateBatchT,
                InputSequenceT,
                InputBatchT,
                MotionT,
                WrenchSequenceT,
            ],
            InputSequenceT,
            StateT,
            MotionT,
        ],
        subtests: SubTests,
    ) -> None:
        full_states = full.forward(inputs, initial_state)
        split, _ = full.split(*descriptions)

        for joint, tip_wrench, mount_motion in zip(
            split_joints, tip_wrenches, mount_motions
        ):
            tip_wrench.replace(full.joint_wrenches(inputs, initial_state, joint=joint))
            mount_motion.replace(
                motion_at_mount_point(full, inputs, initial_state, joint=joint)
            )

        for index, (subchain, inputs_of_subchain, state, joints) in enumerate(
            zip(
                split.subchains,
                subchain_inputs,
                split.states(initial_state),
                subchain_joints,
            )
        ):
            subchain_states = subchain.forward(inputs_of_subchain, state)

            with subtests.test(f"positions of subchain {index}"):
                assert np.allclose(
                    subchain_states.positions(),
                    full_states.positions()[:, joints],
                    atol=1e-4,
                    rtol=1e-4,
                )

            with subtests.test(f"velocities of subchain {index}"):
                # JAX computes in single precision, which loses about 1e-4 rad/s here
                assert np.allclose(
                    subchain_states.velocities(),
                    full_states.velocities()[:, joints],
                    atol=1e-3,
                )


class test_that_states_and_inputs_of_split_chain_combine_to_whole_chain:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        def split_at(joints: Sequence[int]):
            return [
                create_serial.split.at(
                    joint=joint,
                    tip_wrench=create_serial.tip.wrench.external(
                        serial_types.wrench_sequence.constant(horizon=(horizon := 1))
                    ),
                    mount_motion=create_serial.mount.motion.external(
                        serial_types.motion.at_rest(horizon=horizon)
                    ),
                )
                for joint in joints
            ]

        return [
            (
                chain := serial.chain_on_rail(
                    links=serial.triple_pendulum_links(),
                    cart_mass=3.0,
                    gravity=9.81,
                    time=types.time(step_size=0.01),
                    substep_count=1,
                ),
                descriptions := split_at(joints),
                state := serial_types.state.create(
                    positions=np.array(
                        [
                            cart_position := 0.2,
                            first_angle := 0.9,
                            second_angle := -0.4,
                            third_angle := 0.6,
                        ]
                    ),
                    velocities=np.array(
                        [
                            cart_velocity := 0.1,
                            first_angular_velocity := -0.3,
                            second_angular_velocity := 0.8,
                            third_angular_velocity := 0.0,
                        ]
                    ),
                ),
                subchain_inputs := [
                    serial_types.control_input_sequence.create(
                        efforts=np.array([[cart_force := 5.0, first_torque := 3.0]])
                    ),
                    serial_types.control_input_sequence.create(
                        efforts=np.array([[second_torque := 2.0]])
                    ),
                    serial_types.control_input_sequence.create(
                        efforts=np.array([[third_torque := 1.0]])
                    ),
                ],
                expected_states := [
                    np.array(
                        [
                            cart_position,
                            first_angle,
                            cart_velocity,
                            first_angular_velocity,
                        ]
                    ),
                    np.array([second_angle, second_angular_velocity]),
                    np.array([third_angle, third_angular_velocity]),
                ],
                expected_inputs := np.array(
                    [[cart_force, first_torque, second_torque, third_torque]]
                ),
            )
            for joints in [(2, 3), (3, 2)]
        ]

    @backends.parametrize(
        [
            "chain",
            "descriptions",
            "state",
            "subchain_inputs",
            "expected_states",
            "expected_inputs",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
        ),
    )
    def test(
        self,
        chain,
        descriptions: Sequence[SplitDescription],
        state: State,
        subchain_inputs: Sequence[ControlInputSequence],
        expected_states: Sequence[Array],
        expected_inputs: Array,
        subtests: SubTests,
    ) -> None:
        split, combine = chain.split(*descriptions)
        states = split.states(state)

        assert len(states) == len(expected_states)

        for index, (actual, expected) in enumerate(zip(states, expected_states)):
            with subtests.test(f"state of subchain {index}"):
                assert np.allclose(actual, expected)

        with subtests.test("inputs"):
            assert np.allclose(combine.inputs(subchain_inputs), expected_inputs)


class test_that_latest_external_tip_wrench_is_used_in_planner_steps:
    @staticmethod
    def cases(create_serial, serial_types, serial, data, types) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                external := create_serial.tip.wrench.external(
                    serial_types.wrench_sequence.constant(horizon=(horizon := 10))
                ),
                replacement := serial_types.wrench_sequence.constant(
                    horizon=horizon, force_x=5.0, force_y=-40.0, moment=2.0
                ),
                planner_with_external := serial.planner(
                    serial.lower_body(
                        links=serial.triple_pendulum_links()[:1],
                        cart_mass=3.0,
                        tip_wrench=external,
                        tip_point=serial_types.point.of(x=(tip_x := 0.6)),
                        gravity=9.81,
                        time=types.time(step_size=0.05),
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
                        tip_wrench=create_serial.tip.wrench.external(replacement),
                        tip_point=serial_types.point.of(x=tip_x),
                        gravity=9.81,
                        time=types.time(step_size=0.05),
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
            "external",
            "replacement",
            "planner_with_external",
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
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            data=data.jax,
            types=types.jax,
        ),
    )
    def test[ProvidedT, StateT, InputSequenceT](
        self,
        external: types.serial.ExternalTipWrench[ProvidedT],
        replacement: ProvidedT,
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


class test_that_latest_start_step_of_following_mount_motion_is_used_in_planner_steps:
    @staticmethod
    def cases(
        create_serial, serial_types, serial, trajectory, data, types
    ) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)
        time = types.time(step_size=0.05)

        return [
            (
                following := create_serial.mount.motion.following(
                    trajectory.planar.pose.minimum_jerk(
                        start=PlanarPose.origin(),
                        end=(end := PlanarPose.of(x=0.3, y=0.6, angle=0.4)),
                        start_time=0.0,
                        duration=0.5,
                    ),
                    horizon=(horizon := 10),
                    time=time,
                ),
                # Step 20 is at 1 s, and after 0.5 s the trajectory is at rest at the end pose
                start_step := 20,
                planner_with_following := serial.planner(
                    serial.upper_body(
                        links=serial.triple_pendulum_links()[1:],
                        mount_motion=following,
                        gravity=9.81,
                        time=time,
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
                planner_at_rest_at_end := serial.planner(
                    serial.upper_body(
                        links=serial.triple_pendulum_links()[1:],
                        mount_motion=create_serial.mount.motion.external(
                            serial_types.motion.at_rest(horizon=horizon, pose=end)
                        ),
                        gravity=9.81,
                        time=time,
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
            "following",
            "start_step",
            "planner_with_following",
            "planner_at_rest_at_end",
            "nominal_input",
            "initial_state",
            "optimal_input",
        ],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            trajectory=trajectory.numpy,
            data=data.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            trajectory=trajectory.jax,
            data=data.jax,
            types=types.jax,
        ),
    )
    def test[ProvidedT, StateT, InputSequenceT](
        self,
        following: types.serial.FollowingMountMotion[ProvidedT],
        start_step: int,
        planner_with_following: Mppi[StateT, InputSequenceT],
        planner_at_rest_at_end: Mppi[StateT, InputSequenceT],
        nominal_input: InputSequenceT,
        initial_state: StateT,
        optimal_input: serial.OptimalInput[StateT, InputSequenceT],
    ) -> None:
        before = optimal_input(
            planner_with_following,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )
        following.start_at(step=start_step)
        after = optimal_input(
            planner_with_following,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        assert not np.allclose(after, before)
        assert np.allclose(
            after,
            optimal_input(
                planner_at_rest_at_end,
                nominal_input=nominal_input,
                initial_state=initial_state,
            ),
        )


class test_that_latest_external_mount_motion_is_used_in_planner_steps:
    @staticmethod
    def cases(create_serial, serial_types, serial, data, types) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)

        return [
            (
                external := create_serial.mount.motion.external(
                    serial.resting_motion(horizon=(horizon := 10))
                ),
                replacement := serial_types.motion.create(
                    pose=serial_types.pose.of(x=0.3, y=0.6, angle=0.4),
                    velocity=serial_types.velocity.of(x=0.2, angular=-0.5),
                    accelerations=serial_types.acceleration_sequence.create(
                        x=np.full(horizon, 4.0),
                        y=np.full(horizon, -2.0),
                        angular=np.full(horizon, 3.0),
                    ),
                ),
                planner_with_external := serial.planner(
                    serial.upper_body(
                        links=serial.triple_pendulum_links()[1:],
                        mount_motion=external,
                        gravity=9.81,
                        time=types.time(step_size=0.05),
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
                        mount_motion=create_serial.mount.motion.external(replacement),
                        gravity=9.81,
                        time=types.time(step_size=0.05),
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
            "external",
            "replacement",
            "planner_with_external",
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
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            data=data.jax,
            types=types.jax,
        ),
    )
    def test[ProvidedT, StateT, InputSequenceT](
        self,
        external: types.serial.ExternalMountMotion[ProvidedT],
        replacement: ProvidedT,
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


class test_that_point_on_link_moves_with_link:
    @staticmethod
    def cases(serial_types, serial, types) -> Sequence[tuple]:
        def states_of(*, positions: list[float], velocities: list[float]):
            return serial_types.state_sequence.of_states(
                [
                    serial_types.state.create(
                        positions=np.array(positions), velocities=np.array(velocities)
                    )
                ]
            ).batched()

        pendulum = serial.chain_on_fixed_mount(
            links=serial.triple_pendulum_links()[:1],
            gravity=9.81,
            time=types.time(step_size=0.01),
            substep_count=1,
        )
        cart_pendulum = serial.chain_on_rail(
            links=serial.triple_pendulum_links()[:1],
            cart_mass=3.0,
            gravity=9.81,
            time=types.time(step_size=0.01),
            substep_count=1,
        )

        return [
            (
                model := pendulum,
                states := states_of(positions=[0.0], velocities=[2.0]),
                link := 1,
                point := PlanarPoint.of(x=0.6, y=0.0),
                expected_pose := PlanarPose.of(x=0.6, y=0.0, angle=0.0),
                # The point moves perpendicular to the link, at 0.6 m * 2 rad/s
                expected_velocity := PlanarVelocity.of(x=0.0, y=1.2, angular=2.0),
            ),
            (
                model := pendulum,
                states := states_of(positions=[np.pi / 2], velocities=[2.0]),
                link := 1,
                point := PlanarPoint.of(x=0.6, y=0.1),
                expected_pose := PlanarPose.of(x=-0.1, y=0.6, angle=np.pi / 2),
                expected_velocity := PlanarVelocity.of(x=-1.2, y=-0.2, angular=2.0),
            ),
            (
                model := cart_pendulum,
                # The cart is at x = 2 m and moves at 0.5 m/s
                states := states_of(positions=[2.0, 0.0], velocities=[0.5, 2.0]),
                link := 2,
                point := PlanarPoint.of(x=0.6, y=0.0),
                expected_pose := PlanarPose.of(x=2.6, y=0.0, angle=0.0),
                expected_velocity := PlanarVelocity.of(x=0.5, y=1.2, angular=2.0),
            ),
        ]

    @backends.parametrize(
        [
            "model",
            "states",
            "link",
            "point",
            "expected_pose",
            "expected_velocity",
        ],
        numpy=cases(
            serial_types=types.numpy.serial, serial=serial.numpy, types=types.numpy
        ),
        jax=lambda cases=cases: cases(
            serial_types=types.jax.serial, serial=serial.jax, types=types.jax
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
        states: StateBatchT,
        link: int,
        point: PlanarPoint,
        expected_pose: PlanarPose,
        expected_velocity: PlanarVelocity,
    ) -> None:
        pose = model.pose(states, link=link, point=point)
        velocity = model.velocity(states, link=link, point=point)

        assert PlanarPose.of(
            x=pose.x()[0, 0], y=pose.y()[0, 0], angle=pose.angle()[0, 0]
        ) == approx(expected_pose)
        assert PlanarVelocity.of(
            x=velocity.x()[0, 0], y=velocity.y()[0, 0], angular=velocity.angular()[0, 0]
        ) == approx(expected_velocity)


class test_that_quantities_of_a_sequence_and_a_single_state_match_quantities_of_a_batch:
    @staticmethod
    def cases(create_serial, serial_types, serial, types) -> Sequence[tuple]:
        return [
            (
                model := serial.upper_body(
                    links=serial.triple_pendulum_links()[:2],
                    mount_motion=create_serial.mount.motion.external(
                        serial_types.motion.create(
                            pose=serial_types.pose.of(x=1.0, y=0.5, angle=0.2),
                            velocity=serial_types.velocity.of(x=0.5, angular=0.3),
                            accelerations=serial_types.acceleration_sequence.create(
                                x=np.array([0.4, -0.2, 0.1]),
                                y=np.array([0.0, 0.3, -0.1]),
                                angular=np.array([0.2, 0.0, -0.4]),
                            ),
                        )
                    ),
                    gravity=9.81,
                    time=types.time(step_size=0.1),
                    substep_count=1,
                ),
                states := serial_types.state_sequence.of_states(
                    [
                        serial_types.state.create(
                            positions=np.array(positions),
                            velocities=np.array(velocities),
                        )
                        for positions, velocities in [
                            ([0.1, -0.4], [0.5, 0.2]),
                            ([0.2, -0.3], [0.4, 0.6]),
                            ([0.4, -0.1], [0.1, 0.9]),
                        ]
                    ]
                ),
                batch := states.batched(),
                state := states.step(0),
                link := 2,
                point := PlanarPoint.of(x=0.3, y=0.1),
            ),
        ]

    @backends.parametrize(
        ["model", "states", "batch", "state", "link", "point"],
        numpy=cases(
            create_serial=create_model.numpy.serial,
            serial_types=types.numpy.serial,
            serial=serial.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_serial=create_model.jax.serial,
            serial_types=types.jax.serial,
            serial=serial.jax,
            types=types.jax,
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
        subtests: SubTests,
        model: types.serial.Model[
            StateT,
            StateSequenceT,
            StateBatchT,
            InputSequenceT,
            InputBatchT,
            MotionT,
            WrenchSequenceT,
        ],
        states: StateSequenceT,
        batch: StateBatchT,
        state: StateT,
        link: int,
        point: PlanarPoint,
    ) -> None:
        with subtests.test("Pose"):
            pose = model.pose.sequence(states, link=link, point=point)
            batch_pose = model.pose(batch, link=link, point=point)

            assert np.allclose(pose.x(), batch_pose.x()[:, 0])
            assert np.allclose(pose.y(), batch_pose.y()[:, 0])
            assert np.allclose(pose.angle(), batch_pose.angle()[:, 0])
            assert model.pose.state(state, link=link, point=point) == approx(
                PlanarPose.of(
                    x=batch_pose.x()[0, 0],
                    y=batch_pose.y()[0, 0],
                    angle=batch_pose.angle()[0, 0],
                )
            )

        with subtests.test("Velocity"):
            velocity = model.velocity.sequence(states, link=link, point=point)
            batch_velocity = model.velocity(batch, link=link, point=point)

            assert np.allclose(velocity.x(), batch_velocity.x()[:, 0])
            assert np.allclose(velocity.y(), batch_velocity.y()[:, 0])
            assert np.allclose(velocity.angle(), batch_velocity.angular()[:, 0])
            assert model.velocity.state(state, link=link, point=point) == approx(
                PlanarVelocity.of(
                    x=batch_velocity.x()[0, 0],
                    y=batch_velocity.y()[0, 0],
                    angular=batch_velocity.angular()[0, 0],
                )
            )

        with subtests.test("Energy"):
            energy = model.energy.sequence(states)
            batch_energy = model.energy(batch)

            assert np.allclose(energy.kinetic(), batch_energy.kinetic()[:, 0])
            assert np.allclose(energy.potential(), batch_energy.potential()[:, 0])
            assert np.allclose(energy.total(), batch_energy.total()[:, 0])
            assert model.energy.state(state) == approx(
                Energy(
                    kinetic=batch_energy.kinetic()[0, 0],
                    potential=batch_energy.potential()[0, 0],
                )
            )
            assert model.energy.state(state).total == approx(batch_energy.total()[0, 0])

        with subtests.test("Momentum"):
            momentum = model.momentum.sequence(states)
            batch_momentum = model.momentum(batch)

            assert np.allclose(momentum.x(), batch_momentum.x()[:, 0])
            assert np.allclose(momentum.y(), batch_momentum.y()[:, 0])
            assert model.momentum.state(state) == approx(
                PlanarMomentum(
                    x=batch_momentum.x()[0, 0],
                    y=batch_momentum.y()[0, 0],
                )
            )
