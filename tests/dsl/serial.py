from typing import Callable, Protocol, Sequence

from faran import model as create_model, mppi as create_mppi, models, types, Mppi
from faran.types import NumPyControlInputBatch, PlanarPose, PlanarPoint
from faran.models import (
    NumPySerialLink,
    NumPySerialMotion,
    NumPySerialControlInputSequence,
    NumPySerialModel,
    NumPySerialState,
    NumPySerialExternalMotion,
    NumPySerialExternalTipWrench,
)

from jaxtyping import Float
from numtypes import Array

import numpy as np

from tests.dsl.costs import numpy as numpy_costs, jax as jax_costs
from tests.dsl.stubs import Sampler

type JaxControlInputBatch = types.jax.ControlInputBatch
type JaxSerialLink = types.jax.serial.Link
type JaxSerialMotion = types.jax.serial.Motion
type JaxSerialControlInputSequence = types.jax.serial.ControlInputSequence
type JaxSerialState = types.jax.serial.State
type JaxSerialModel = models.JaxSerialModel
type JaxSerialExternalMotion = models.JaxSerialExternalMotion
type JaxSerialExternalTipWrench = models.JaxSerialExternalTipWrench
type NumPyTime = types.numpy.Time
type JaxTime = types.jax.Time


class Drift[ModelT, InputSequenceT, StateT](Protocol):
    def __call__(
        self, model: ModelT, *, inputs: InputSequenceT, initial_state: StateT
    ) -> float:
        """Returns the largest change of a conserved quantity over the simulated inputs."""
        ...


class MotionAtMountPoint[ModelT, InputSequenceT, StateT, MotionT](Protocol):
    def __call__(
        self, full: ModelT, inputs: InputSequenceT, initial_state: StateT, *, joint: int
    ) -> MotionT:
        """Returns the motion of link k at the mount point of the split at joint k, over
        the simulated inputs of the whole chain."""
        ...


class OptimalInput[StateT, InputSequenceT](Protocol):
    def __call__(
        self,
        planner: Mppi[StateT, InputSequenceT],
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Float[Array, "T D_u"]:
        """Returns the optimal input of one planner step."""
        ...


def triple_pendulum_links[LinkT, JointT](
    *, link: Callable[..., LinkT], revolute: Callable[..., JointT]
) -> list[LinkT]:
    return [
        link(
            joint=revolute(),
            mass=1.2,
            center_of_mass=PlanarPoint.of(x=0.3),
            inertia=0.036,
        ),
        link(
            joint=revolute(origin=PlanarPose.of(x=0.6)),
            mass=0.8,
            center_of_mass=PlanarPoint.of(x=0.25),
            inertia=0.017,
        ),
        link(
            joint=revolute(origin=PlanarPose.of(x=0.5)),
            mass=0.4,
            center_of_mass=PlanarPoint.of(x=0.15),
            inertia=0.003,
        ),
    ]


def largest_change(values: Float[Array, " T"]) -> float:
    return float(np.abs(values - values[0]).max())


class check:
    @staticmethod
    def motions_are_close(
        actual: NumPySerialMotion | JaxSerialMotion,
        expected: NumPySerialMotion | JaxSerialMotion,
        *,
        atol: float,
    ) -> bool:
        for quantity, actual_value, expected_value in (
            ("x", actual.x, expected.x),
            ("y", actual.y, expected.y),
            ("angle", actual.angle, expected.angle),
            ("velocity_x", actual.velocity_x, expected.velocity_x),
            ("velocity_y", actual.velocity_y, expected.velocity_y),
            ("angular_velocity", actual.angular_velocity, expected.angular_velocity),
        ):
            assert abs(actual_value - expected_value) <= atol, (
                f"The initial {quantity} of the motion is {actual_value}, but "
                f"{expected_value} was expected, with a tolerance of {atol}."
            )

        for quantity, actual_values, expected_values in (
            ("acceleration_x", actual.acceleration_x, expected.acceleration_x),
            ("acceleration_y", actual.acceleration_y, expected.acceleration_y),
            (
                "angular_acceleration",
                actual.angular_acceleration,
                expected.angular_acceleration,
            ),
        ):
            step = int(np.argmax(np.abs(actual_values - expected_values)))

            assert abs(actual_values[step] - expected_values[step]) <= atol, (
                f"The {quantity} of the motion in time step {step} is "
                f"{actual_values[step]}, but {expected_values[step]} was expected, with a "
                f"tolerance of {atol}."
            )

        return True


class numpy:
    @staticmethod
    def time(*, step_size: float) -> NumPyTime:
        return types.numpy.time(step_size=step_size)

    @staticmethod
    def triple_pendulum_links() -> list[NumPySerialLink]:
        """Returns three links that are uniform rods, attached by revolute joints."""
        return triple_pendulum_links(
            link=types.numpy.serial.link.create,
            revolute=types.numpy.serial.joint.revolute,
        )

    @staticmethod
    def resting_motion(*, horizon: int) -> NumPySerialMotion:
        """Returns a motion that stays at the origin for the given horizon."""
        return types.numpy.serial.motion.at_rest(horizon=horizon)

    @staticmethod
    def chain_on_rail(
        *,
        links: Sequence[NumPySerialLink],
        cart_mass: float,
        gravity: float,
        time: NumPyTime,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns the links on a cart that slides along x, with no tip wrench."""
        serial = create_model.numpy.serial

        return serial.dynamical(
            mount=serial.mount.fixed(),
            links=[
                types.numpy.serial.link.create(
                    joint=types.numpy.serial.joint.prismatic(), mass=cart_mass
                ),
                *links,
            ],
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def chain_on_fixed_mount(
        *,
        links: Sequence[NumPySerialLink],
        gravity: float,
        time: NumPyTime,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns a chain on the world frame with no tip wrench."""
        serial = create_model.numpy.serial

        return serial.dynamical(
            mount=serial.mount.fixed(),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def lower_body(
        *,
        links: Sequence[NumPySerialLink],
        cart_mass: float,
        tip_wrench: NumPySerialExternalTipWrench,
        tip_point: PlanarPoint,
        gravity: float,
        time: NumPyTime,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns the links on a cart that slides along x, with the wrench of
        `tip_wrench` at a point of the last link."""
        serial = create_model.numpy.serial

        return serial.dynamical(
            mount=serial.mount.fixed(),
            links=[
                types.numpy.serial.link.create(
                    joint=types.numpy.serial.joint.prismatic(), mass=cart_mass
                ),
                *links,
            ],
            tip_wrench=serial.tip_wrench.provided(tip_wrench, point=tip_point),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def upper_body(
        *,
        links: Sequence[NumPySerialLink],
        mount_motion: NumPySerialExternalMotion,
        gravity: float,
        time: NumPyTime,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns a chain on a mount that moves as `mount_motion` provides, with no tip
        wrench."""
        serial = create_model.numpy.serial

        return serial.dynamical(
            mount=serial.mount.moving(motion=mount_motion),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def planner(
        model: NumPySerialModel,
        *,
        samples: NumPyControlInputBatch,
        nominal_input: NumPySerialControlInputSequence,
    ) -> Mppi[NumPySerialState, NumPySerialControlInputSequence]:
        """Returns an MPPI planner that always evaluates the given samples and penalizes
        the squared distance of the states from the origin."""
        return create_mppi.numpy.base(
            model=model,
            cost_function=numpy_costs.quadratic_distance_to_origin(),
            sampler=Sampler.returns(samples, when_nominal_input_is=nominal_input),
        )

    @staticmethod
    def optimal_input(
        planner: Mppi[NumPySerialState, NumPySerialControlInputSequence],
        *,
        nominal_input: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
    ) -> Float[Array, "T D_u"]:
        """Returns the optimal input of one planner step at unit temperature."""
        return np.asarray(
            planner.step(
                temperature=1.0,
                nominal_input=nominal_input,
                initial_state=initial_state,
            ).optimal
        )

    @staticmethod
    def energy_drift(
        model: NumPySerialModel,
        *,
        inputs: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
    ) -> float:
        """Returns the largest change of the total energy from its initial value over
        the simulated inputs, in J."""
        states = model.forward(inputs, initial_state).batched()

        return largest_change(model.energy(states).total()[:, 0])

    @staticmethod
    def momentum_drift(
        model: NumPySerialModel,
        *,
        inputs: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
    ) -> float:
        """Returns the largest change of the momentum along x from its initial value
        over the simulated inputs, in kg m/s."""
        states = model.forward(inputs, initial_state).batched()

        return largest_change(model.momentum(states).x()[:, 0])


class jax:
    @staticmethod
    def time(*, step_size: float) -> JaxTime:
        return types.jax.time(step_size=step_size)

    @staticmethod
    def triple_pendulum_links() -> list[JaxSerialLink]:
        """Returns three links that are uniform rods, attached by revolute joints."""
        return triple_pendulum_links(
            link=types.jax.serial.link.create,
            revolute=types.jax.serial.joint.revolute,
        )

    @staticmethod
    def resting_motion(*, horizon: int) -> JaxSerialMotion:
        """Returns a motion that stays at the origin for the given horizon."""
        return types.jax.serial.motion.at_rest(horizon=horizon)

    @staticmethod
    def chain_on_rail(
        *,
        links: Sequence[JaxSerialLink],
        cart_mass: float,
        gravity: float,
        time: JaxTime,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns the links on a cart that slides along x, with no tip wrench."""
        serial = create_model.jax.serial

        return serial.dynamical(
            mount=serial.mount.fixed(),
            links=[
                types.jax.serial.link.create(
                    joint=types.jax.serial.joint.prismatic(), mass=cart_mass
                ),
                *links,
            ],
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def chain_on_fixed_mount(
        *,
        links: Sequence[JaxSerialLink],
        gravity: float,
        time: JaxTime,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns a chain on the world frame with no tip wrench."""
        serial = create_model.jax.serial

        return serial.dynamical(
            mount=serial.mount.fixed(),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def lower_body(
        *,
        links: Sequence[JaxSerialLink],
        cart_mass: float,
        tip_wrench: JaxSerialExternalTipWrench,
        tip_point: PlanarPoint,
        gravity: float,
        time: JaxTime,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns the links on a cart that slides along x, with the wrench of
        `tip_wrench` at a point of the last link."""
        serial = create_model.jax.serial

        return serial.dynamical(
            mount=serial.mount.fixed(),
            links=[
                types.jax.serial.link.create(
                    joint=types.jax.serial.joint.prismatic(), mass=cart_mass
                ),
                *links,
            ],
            tip_wrench=serial.tip_wrench.provided(tip_wrench, point=tip_point),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def upper_body(
        *,
        links: Sequence[JaxSerialLink],
        mount_motion: JaxSerialExternalMotion,
        gravity: float,
        time: JaxTime,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns a chain on a mount that moves as `mount_motion` provides, with no tip
        wrench."""
        serial = create_model.jax.serial

        return serial.dynamical(
            mount=serial.mount.moving(motion=mount_motion),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=substep_count
            ),
        )

    @staticmethod
    def planner(
        model: JaxSerialModel,
        *,
        samples: JaxControlInputBatch,
        nominal_input: JaxSerialControlInputSequence,
    ) -> Mppi[JaxSerialState, JaxSerialControlInputSequence]:
        """Returns an MPPI planner that always evaluates the given samples and penalizes
        the squared distance of the states from the origin."""
        return create_mppi.jax.base(
            model=model,
            cost_function=jax_costs.quadratic_distance_to_origin(),
            sampler=Sampler.returns(samples, when_nominal_input_is=nominal_input),
        )

    @staticmethod
    def optimal_input(
        planner: Mppi[JaxSerialState, JaxSerialControlInputSequence],
        *,
        nominal_input: JaxSerialControlInputSequence,
        initial_state: JaxSerialState,
    ) -> Float[Array, "T D_u"]:
        """Returns the optimal input of one planner step at unit temperature."""
        return np.asarray(
            planner.step(
                temperature=1.0,
                nominal_input=nominal_input,
                initial_state=initial_state,
            ).optimal
        )

    @staticmethod
    def energy_drift(
        model: JaxSerialModel,
        *,
        inputs: JaxSerialControlInputSequence,
        initial_state: JaxSerialState,
    ) -> float:
        """Returns the largest change of the total energy from its initial value over
        the simulated inputs, in J."""
        states = model.forward(inputs, initial_state).batched()

        return largest_change(model.energy(states).total()[:, 0])

    @staticmethod
    def momentum_drift(
        model: JaxSerialModel,
        *,
        inputs: JaxSerialControlInputSequence,
        initial_state: JaxSerialState,
    ) -> float:
        """Returns the largest change of the momentum along x from its initial value
        over the simulated inputs, in kg m/s."""
        states = model.forward(inputs, initial_state).batched()

        return largest_change(model.momentum(states).x()[:, 0])
