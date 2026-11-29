from typing import Sequence
from dataclasses import dataclass
from functools import partial

from faran.types import JaxControlInputBatch, SerialModel
from faran.states import JaxSimpleControlInputBatch
from faran.models.serial.chain import SerialLink
from faran.models.serial.chain.common import (
    assert_coordinate_count,
    assert_is_link,
    assert_is_joint,
)
from faran.models.serial.chain.accelerated import (
    JaxSerialChain,
    JaxSerialMount,
    clipped,
)
from faran.models.serial.kinematics.common import Frame, MountFrames
from faran.models.serial.kinematics.accelerated import mount_and_link_frames
from faran.models.serial.dynamics.common import Wrench
from faran.models.serial.dynamics.accelerated import accelerations_of, joint_wrenches
from faran.models.serial.integration.common import Integration
from faran.models.serial.integration import JaxSerialIntegrationScheme
from faran.models.serial.states import (
    JaxSerialState,
    JaxSerialStateSequence,
    JaxSerialStateBatch,
    JaxSerialControlInputSequence,
)
from faran.models.serial.tip import JaxSerialWrenchSequence
from faran.models.serial.tip.accelerated import JaxSerialTipWrench
from faran.models.serial.mount import JaxSerialMotion
from faran.models.serial.pose import JaxSerialPoses
from faran.models.serial.pose.accelerated import poses_of
from faran.models.serial.energy import JaxSerialEnergy
from faran.models.serial.energy.accelerated import energy_of
from faran.models.serial.momentum import JaxSerialMomentum
from faran.models.serial.momentum.accelerated import momentum_of

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


@dataclass(kw_only=True, frozen=True)
class JaxSerialModel(
    SerialModel[
        JaxSerialState,
        JaxSerialStateSequence,
        JaxSerialStateBatch,
        JaxSerialControlInputSequence,
        JaxControlInputBatch,
        JaxSerialMotion,
        JaxSerialWrenchSequence,
    ]
):
    """Planar serial chain of links on a mount, with gravity along -y.

    Each link is attached to its parent by a revolute or prismatic joint. The inputs
    hold one effort per joint, as `JaxSerialControlInputSequence` does, and are clipped
    to their limits.
    """

    mount: JaxSerialMount
    links: tuple[SerialLink, ...]
    tip_wrench: JaxSerialTipWrench
    gravity: float
    integration_scheme: JaxSerialIntegrationScheme

    @staticmethod
    def create(
        *,
        mount: JaxSerialMount,
        links: Sequence[SerialLink],
        tip_wrench: JaxSerialTipWrench,
        gravity: float,
        integration_scheme: JaxSerialIntegrationScheme,
    ) -> "JaxSerialModel":
        """Creates a serial chain model.

        Args:
            mount: What the first joint attaches the chain to.
            links: The links from the mount outward. Must not be empty.
            tip_wrench: The wrench applied to the last link.
            gravity: Gravitational acceleration, in m/s².
            integration_scheme: Integrates the motion of the chain over each time step.
        """
        assert len(links) > 0, "A serial chain needs at least one link."

        return JaxSerialModel(
            mount=mount,
            links=tuple(links),
            tip_wrench=tip_wrench,
            gravity=gravity,
            integration_scheme=integration_scheme,
        )

    def simulate(
        self, inputs: JaxControlInputBatch, initial_state: JaxSerialState
    ) -> JaxSerialStateBatch:
        integration = self._integrate(inputs.array, initial_state)

        return JaxSerialStateBatch.of_coordinates(
            positions=integration.step_positions,
            velocities=integration.step_velocities,
        )

    def step(
        self, inputs: JaxSerialControlInputSequence, state: JaxSerialState
    ) -> JaxSerialState:
        first_input = JaxSimpleControlInputBatch(inputs.array[:1, :, None])

        return JaxSerialState(self.simulate(first_input, state).array[0, :, 0])

    def forward(
        self, inputs: JaxSerialControlInputSequence, state: JaxSerialState
    ) -> JaxSerialStateSequence:
        return self.simulate(JaxSimpleControlInputBatch.of(inputs), state).rollout(0)

    def pose(self, states: JaxSerialStateBatch, *, link: int) -> JaxSerialPoses:
        """Returns the pose of the mount or a link after each time step. Link 0 is the
        mount and link k is the k-th link from the mount."""
        assert_is_link(link_count=len(self.links), link=link)
        self._assert_matches(states)

        return poses_of(
            states.positions_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
            link=link,
        )

    def energy(self, states: JaxSerialStateBatch) -> JaxSerialEnergy:
        """Returns the energy of the chain after each time step, including the motion
        of a moving mount."""
        self._assert_matches(states)

        return energy_of(
            states.positions_array,
            states.velocities_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
        )

    def momentum(self, states: JaxSerialStateBatch) -> JaxSerialMomentum:
        """Returns the linear momentum of the chain after each time step, including the
        motion of a moving mount."""
        self._assert_matches(states)

        return momentum_of(
            states.positions_array,
            states.velocities_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
        )

    def motion(
        self,
        inputs: JaxSerialControlInputSequence,
        initial_state: JaxSerialState,
        *,
        link: int,
    ) -> JaxSerialMotion:
        """Returns the motion of the mount or a link over the simulated inputs. Link 0
        is the mount and link k is the k-th link from the mount. The acceleration of
        each time step is the integration scheme's mean over the time step."""
        assert_is_link(link_count=len(self.links), link=link)

        return motion_of(
            self._integrate(inputs.array[..., None], initial_state),
            self._mount_frames(horizon=inputs.horizon).evaluations,
            chain=self._chain,
            integration_scheme=self.integration_scheme,
            link=link,
        )

    def joint_wrenches(
        self,
        inputs: JaxSerialControlInputSequence,
        initial_state: JaxSerialState,
        *,
        joint: int,
    ) -> JaxSerialWrenchSequence:
        """Returns the wrench that the parent exerts on the child link at a joint, over
        the simulated inputs. The moment is about the child link's origin at joint
        position zero, which is fixed relative to the parent. Joint 0 attaches the first
        link to the mount. The wrench of each time step is the integration scheme's mean
        over the time step."""
        assert_is_joint(link_count=len(self.links), joint=joint)

        return joint_wrench_sequence(
            self._integrate(inputs.array[..., None], initial_state),
            self._mount_frames(horizon=inputs.horizon).evaluations,
            self.tip_wrench.sequence(horizon=inputs.horizon),
            chain=self._chain,
            integration_scheme=self.integration_scheme,
            joint=joint,
        )

    @property
    def time_step_size(self) -> float:
        return self.integration_scheme.time_step_size

    @property
    def _chain(self) -> JaxSerialChain:
        return JaxSerialChain(
            links=self.links, tip_point=self.tip_wrench.point, gravity=self.gravity
        )

    def _integrate(
        self, inputs: Float[JaxArray, "T D_u M"], initial_state: JaxSerialState
    ) -> Integration:
        chain = self._chain
        coordinate_count = chain.coordinate_count
        assert_coordinate_count(
            expected=coordinate_count, found=inputs.shape[1], name="inputs"
        )
        assert_coordinate_count(
            expected=coordinate_count,
            found=initial_state.coordinate_count,
            name="state",
        )
        horizon = inputs.shape[0]

        return integrated_chain(
            inputs,
            initial_state.array[:coordinate_count],
            initial_state.array[coordinate_count:],
            self._mount_frames(horizon=horizon).evaluations,
            self.tip_wrench.sequence(horizon=horizon),
            chain=chain,
            integration_scheme=self.integration_scheme,
        )

    def _mount_frames(self, *, horizon: int) -> MountFrames:
        return self.mount.mount_frames(
            horizon=horizon, integration_scheme=self.integration_scheme
        )

    def _assert_matches(self, states: JaxSerialStateBatch) -> None:
        assert_coordinate_count(
            expected=len(self.links),
            found=states.coordinate_count,
            name="state batch",
        )


@partial(jax.jit, static_argnames=("chain", "integration_scheme"))
def integrated_chain(
    inputs: Float[JaxArray, "T D M"],
    initial_positions: Float[JaxArray, " D"],
    initial_velocities: Float[JaxArray, " D"],
    mount: Frame,
    tips: Wrench,
    *,
    chain: JaxSerialChain,
    integration_scheme: JaxSerialIntegrationScheme,
) -> Integration:
    def accelerations(
        positions: Float[JaxArray, "D M"],
        velocities: Float[JaxArray, "D M"],
        step: tuple[Float[JaxArray, "D M"], Wrench],
        evaluation: Frame,
    ) -> Float[JaxArray, "D M"]:
        step_inputs, tip = step

        return accelerations_of(
            positions, velocities, step_inputs, evaluation, tip, chain=chain
        )

    rollout_count = inputs.shape[2]

    return integration_scheme.integrate(
        rollouts_of(initial_positions, count=rollout_count),
        rollouts_of(initial_velocities, count=rollout_count),
        steps=(clipped(inputs, chain=chain), tips),
        evaluations=mount,
        accelerations=accelerations,
    )


@partial(jax.jit, static_argnames=("chain", "integration_scheme", "link"))
def motion_of(
    integration: Integration,
    mount: Frame,
    *,
    chain: JaxSerialChain,
    integration_scheme: JaxSerialIntegrationScheme,
    link: int,
) -> JaxSerialMotion:
    motion = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions, axis=2),
        velocities=per_coordinate(integration.velocities, axis=2),
        accelerations=per_coordinate(integration.accelerations, axis=2),
    )[link]

    return JaxSerialMotion(
        x=initial_value(motion.x),
        y=initial_value(motion.y),
        heading=initial_value(motion.angle),
        velocity_x=initial_value(motion.velocity_x),
        velocity_y=initial_value(motion.velocity_y),
        angular_velocity=initial_value(motion.angular_velocity),
        acceleration_x=integration_scheme.step_mean(motion.acceleration_x)[:, 0],
        acceleration_y=integration_scheme.step_mean(motion.acceleration_y)[:, 0],
        angular_acceleration=integration_scheme.step_mean(motion.angular_acceleration)[
            :, 0
        ],
    )


@partial(jax.jit, static_argnames=("chain", "integration_scheme", "joint"))
def joint_wrench_sequence(
    integration: Integration,
    mount: Frame,
    tips: Wrench,
    *,
    chain: JaxSerialChain,
    integration_scheme: JaxSerialIntegrationScheme,
    joint: int,
) -> JaxSerialWrenchSequence:
    wrench = joint_wrenches(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions, axis=2),
        velocities=per_coordinate(integration.velocities, axis=2),
        accelerations=per_coordinate(integration.accelerations, axis=2),
        tip=Wrench(*(component[:, None, None] for component in tips)),
    )[joint]

    return JaxSerialWrenchSequence(
        force_x_array=integration_scheme.step_mean(wrench.force_x)[:, 0],
        force_y_array=integration_scheme.step_mean(wrench.force_y)[:, 0],
        moment_array=integration_scheme.step_mean(wrench.moment)[:, 0],
    )


def initial_value(values: Float[JaxArray, "T S 1"]) -> Float[JaxArray, ""]:
    return values[0, 0, 0]


def rollouts_of(values: Float[JaxArray, " D"], *, count: int) -> Float[JaxArray, "D M"]:
    return jnp.tile(values[:, None], (1, count))


def per_coordinate(
    values: Float[JaxArray, "..."], *, axis: int
) -> list[Float[JaxArray, "..."]]:
    return list(jnp.moveaxis(values, axis, 0))
