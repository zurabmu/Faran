from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol, Sequence

from faran import model as create_model, mppi as create_mppi, types, Mppi
from faran.types import NumPyControlInputBatch
from faran.models import (
    NumPySerialLink,
    NumPySerialMotion,
    NumPySerialMovingMount,
    NumPySerialControlInputSequence,
    NumPySerialModel,
    NumPySerialState,
    NumPySerialStoredMotion,
    NumPySerialStoredTipWrench,
    SerialPose,
    SerialPoint,
)

from jaxtyping import Float
from numtypes import Array

import numpy as np

from tests.dsl.costs import numpy as numpy_costs, jax as jax_costs
from tests.dsl.stubs import Sampler

if TYPE_CHECKING:
    from faran.types import JaxControlInputBatch
    from faran.models import (
        JaxSerialLink,
        JaxSerialMotion,
        JaxSerialMovingMount,
        JaxSerialControlInputSequence,
        JaxSerialModel,
        JaxSerialState,
        JaxSerialStoredMotion,
        JaxSerialStoredTipWrench,
    )


class Drift[ModelT, InputSequenceT, StateT](Protocol):
    def __call__(
        self, model: ModelT, *, inputs: InputSequenceT, initial_state: StateT
    ) -> float:
        """Returns the largest change of a conserved quantity over the simulated inputs."""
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
            center_of_mass=SerialPoint(x=0.3),
            inertia=0.036,
        ),
        link(
            joint=revolute(origin=SerialPose(x=0.6)),
            mass=0.8,
            center_of_mass=SerialPoint(x=0.25),
            inertia=0.017,
        ),
        link(
            joint=revolute(origin=SerialPose(x=0.5)),
            mass=0.4,
            center_of_mass=SerialPoint(x=0.15),
            inertia=0.003,
        ),
    ]


def largest_change(values: Float[Array, " T"]) -> float:
    return float(np.abs(values - values[0]).max())


class numpy:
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
    def resting_moving_mount(*, horizon: int) -> NumPySerialMovingMount:
        """Returns a moving mount that stays at the origin for the given horizon."""
        serial = create_model.numpy.serial

        return serial.mount.moving(
            motion=serial.provider.stored_motion(numpy.resting_motion(horizon=horizon))
        )

    @staticmethod
    def chain_on_rail(
        *,
        links: Sequence[NumPySerialLink],
        cart_mass: float,
        gravity: float,
        time_step_size: float,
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
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def chain_on_fixed_mount(
        *,
        links: Sequence[NumPySerialLink],
        gravity: float,
        time_step_size: float,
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
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def chain_on_resting_mount(
        *,
        links: Sequence[NumPySerialLink],
        horizon: int,
        gravity: float,
        time_step_size: float,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns a chain on a moving mount that stays at the origin, with no tip
        wrench."""
        serial = create_model.numpy.serial

        return serial.dynamical(
            mount=numpy.resting_moving_mount(horizon=horizon),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def lower_body(
        *,
        links: Sequence[NumPySerialLink],
        cart_mass: float,
        tip_wrench: NumPySerialStoredTipWrench,
        tip_point: tuple[float, float],
        gravity: float,
        time_step_size: float,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns the links on a cart that slides along x, with the stored wrench at a
        point of the last link."""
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
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def upper_body(
        *,
        links: Sequence[NumPySerialLink],
        mount_motion: NumPySerialStoredMotion,
        gravity: float,
        time_step_size: float,
        substep_count: int,
    ) -> NumPySerialModel:
        """Returns a chain on a mount that moves as stored, with no tip wrench."""
        serial = create_model.numpy.serial

        return serial.dynamical(
            mount=serial.mount.moving(motion=mount_motion),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time_step_size=time_step_size, substep_count=substep_count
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
        """Returns the largest change of the horizontal momentum from its initial value
        over the simulated inputs, in kg m/s."""
        states = model.forward(inputs, initial_state).batched()

        return largest_change(model.momentum(states).horizontal()[:, 0])


class jax:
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
    def resting_moving_mount(*, horizon: int) -> JaxSerialMovingMount:
        """Returns a moving mount that stays at the origin for the given horizon."""
        serial = create_model.jax.serial

        return serial.mount.moving(
            motion=serial.provider.stored_motion(jax.resting_motion(horizon=horizon))
        )

    @staticmethod
    def chain_on_rail(
        *,
        links: Sequence[JaxSerialLink],
        cart_mass: float,
        gravity: float,
        time_step_size: float,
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
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def chain_on_fixed_mount(
        *,
        links: Sequence[JaxSerialLink],
        gravity: float,
        time_step_size: float,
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
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def chain_on_resting_mount(
        *,
        links: Sequence[JaxSerialLink],
        horizon: int,
        gravity: float,
        time_step_size: float,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns a chain on a moving mount that stays at the origin, with no tip
        wrench."""
        serial = create_model.jax.serial

        return serial.dynamical(
            mount=jax.resting_moving_mount(horizon=horizon),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def lower_body(
        *,
        links: Sequence[JaxSerialLink],
        cart_mass: float,
        tip_wrench: JaxSerialStoredTipWrench,
        tip_point: tuple[float, float],
        gravity: float,
        time_step_size: float,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns the links on a cart that slides along x, with the stored wrench at a
        point of the last link."""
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
                time_step_size=time_step_size, substep_count=substep_count
            ),
        )

    @staticmethod
    def upper_body(
        *,
        links: Sequence[JaxSerialLink],
        mount_motion: JaxSerialStoredMotion,
        gravity: float,
        time_step_size: float,
        substep_count: int,
    ) -> JaxSerialModel:
        """Returns a chain on a mount that moves as stored, with no tip wrench."""
        serial = create_model.jax.serial

        return serial.dynamical(
            mount=serial.mount.moving(motion=mount_motion),
            links=links,
            tip_wrench=serial.tip_wrench.none(),
            gravity=gravity,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time_step_size=time_step_size, substep_count=substep_count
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
        """Returns the largest change of the horizontal momentum from its initial value
        over the simulated inputs, in kg m/s."""
        states = model.forward(inputs, initial_state).batched()

        return largest_change(model.momentum(states).horizontal()[:, 0])
