from typing import Sequence
from dataclasses import dataclass

from faran.types import Array, NumPyControlInputBatch, SerialModel
from faran.states import NumPySimpleControlInputBatch
from faran.models.serial.chain import SerialLink
from faran.models.serial.chain.common import (
    assert_coordinate_count,
    assert_is_link,
    assert_is_joint,
)
from faran.models.serial.chain.basic import NumPySerialChain, NumPySerialMount, clipped
from faran.models.serial.kinematics.common import Frame, MountFrames
from faran.models.serial.kinematics.basic import mount_and_link_frames, frame_at
from faran.models.serial.dynamics.common import Wrench
from faran.models.serial.dynamics.basic import (
    accelerations_of,
    joint_wrenches,
    wrench_at,
)
from faran.models.serial.integration.common import Integration
from faran.models.serial.integration import NumPySerialIntegrationScheme
from faran.models.serial.states import (
    NumPySerialState,
    NumPySerialStateSequence,
    NumPySerialStateBatch,
    NumPySerialControlInputSequence,
)
from faran.models.serial.tip import NumPySerialWrenchSequence
from faran.models.serial.tip.basic import NumPySerialTipWrench
from faran.models.serial.mount import NumPySerialMotion
from faran.models.serial.pose import NumPySerialPoses
from faran.models.serial.pose.basic import poses_of
from faran.models.serial.energy import NumPySerialEnergy
from faran.models.serial.energy.basic import energy_of
from faran.models.serial.momentum import NumPySerialMomentum
from faran.models.serial.momentum.basic import momentum_of

from jaxtyping import Float

import numpy as np


@dataclass(kw_only=True, frozen=True)
class NumPySerialModel(
    SerialModel[
        NumPySerialState,
        NumPySerialStateSequence,
        NumPySerialStateBatch,
        NumPySerialControlInputSequence,
        NumPyControlInputBatch,
        NumPySerialMotion,
        NumPySerialWrenchSequence,
    ]
):
    """Planar serial chain of links on a mount, with gravity along -y.

    Each link is attached to its parent by a revolute or prismatic joint. The inputs
    hold one effort per joint, as `NumPySerialControlInputSequence` does, and are
    clipped to their limits.
    """

    chain: NumPySerialChain
    tip_wrench: NumPySerialTipWrench
    integration_scheme: NumPySerialIntegrationScheme

    @staticmethod
    def create(
        *,
        mount: NumPySerialMount,
        links: Sequence[SerialLink],
        tip_wrench: NumPySerialTipWrench,
        gravity: float,
        integration_scheme: NumPySerialIntegrationScheme,
    ) -> "NumPySerialModel":
        """Creates a serial chain model.

        Args:
            mount: What the first joint attaches the chain to.
            links: The links from the mount outward. Must not be empty.
            tip_wrench: The wrench applied to the last link.
            gravity: Gravitational acceleration, in m/s².
            integration_scheme: Integrates the motion of the chain over each time step.
        """
        assert len(links) > 0, "A serial chain needs at least one link."

        return NumPySerialModel(
            chain=NumPySerialChain(
                mount=mount,
                links=tuple(links),
                tip_point=tip_wrench.point,
                gravity=gravity,
            ),
            tip_wrench=tip_wrench,
            integration_scheme=integration_scheme,
        )

    def simulate(
        self, inputs: NumPyControlInputBatch, initial_state: NumPySerialState
    ) -> NumPySerialStateBatch:
        integration = self._integrate(inputs.array, initial_state)

        return NumPySerialStateBatch.of_coordinates(
            positions=integration.step_positions,
            velocities=integration.step_velocities,
        )

    def step(
        self, inputs: NumPySerialControlInputSequence, state: NumPySerialState
    ) -> NumPySerialState:
        first_input = NumPySimpleControlInputBatch(inputs.array[:1, :, None])

        return NumPySerialState(self.simulate(first_input, state).array[0, :, 0])

    def forward(
        self, inputs: NumPySerialControlInputSequence, state: NumPySerialState
    ) -> NumPySerialStateSequence:
        return self.simulate(NumPySimpleControlInputBatch.of(inputs), state).rollout(0)

    def pose(self, states: NumPySerialStateBatch, *, link: int) -> NumPySerialPoses:
        """Returns the pose of the mount or a link after each time step. Link 0 is the
        mount and link k is the k-th link from the mount."""
        assert_is_link(link_count=len(self.chain.links), link=link)
        self._assert_matches(states)

        return poses_of(
            chain=self.chain,
            positions=per_coordinate(states.positions(), axis=1),
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            link=link,
        )

    def energy(self, states: NumPySerialStateBatch) -> NumPySerialEnergy:
        """Returns the energy of the chain after each time step, including the motion
        of a moving mount."""
        self._assert_matches(states)

        return energy_of(
            chain=self.chain,
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            positions=per_coordinate(states.positions(), axis=1),
            velocities=per_coordinate(states.velocities(), axis=1),
        )

    def momentum(self, states: NumPySerialStateBatch) -> NumPySerialMomentum:
        """Returns the linear momentum of the chain after each time step, including the
        motion of a moving mount."""
        self._assert_matches(states)

        return momentum_of(
            chain=self.chain,
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            positions=per_coordinate(states.positions(), axis=1),
            velocities=per_coordinate(states.velocities(), axis=1),
        )

    def motion(
        self,
        inputs: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
        *,
        link: int,
    ) -> NumPySerialMotion:
        """Returns the motion of the mount or a link over the simulated inputs. Link 0
        is the mount and link k is the k-th link from the mount. The acceleration of
        each time step is the integration scheme's mean over the time step."""
        assert_is_link(link_count=len(self.chain.links), link=link)

        return motion_of(
            chain=self.chain,
            integration=self._integrate(inputs.array[..., None], initial_state),
            mount=self._mount_frames(horizon=inputs.horizon).evaluations,
            integration_scheme=self.integration_scheme,
            link=link,
        )

    def joint_wrenches(
        self,
        inputs: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
        *,
        joint: int,
    ) -> NumPySerialWrenchSequence:
        """Returns the wrench that the parent exerts on the child link at a joint, over
        the simulated inputs. The moment is about the child link's origin at joint
        position zero, which is fixed relative to the parent. Joint 0 attaches the first
        link to the mount. The wrench of each time step is the integration scheme's mean
        over the time step."""
        assert_is_joint(link_count=len(self.chain.links), joint=joint)

        return joint_wrench_sequence(
            chain=self.chain,
            integration=self._integrate(inputs.array[..., None], initial_state),
            mount=self._mount_frames(horizon=inputs.horizon).evaluations,
            tips=self.tip_wrench.sequence(horizon=inputs.horizon),
            integration_scheme=self.integration_scheme,
            joint=joint,
        )

    @property
    def time_step_size(self) -> float:
        return self.integration_scheme.time_step_size

    def _integrate(
        self, inputs: Float[Array, "T D_u M"], initial_state: NumPySerialState
    ) -> Integration:
        assert_coordinate_count(
            expected=self.chain.coordinate_count, found=inputs.shape[1], name="inputs"
        )
        assert_coordinate_count(
            expected=self.chain.coordinate_count,
            found=initial_state.coordinate_count,
            name="state",
        )
        horizon, _, rollout_count = inputs.shape

        return integrated_chain(
            chain=self.chain,
            integration_scheme=self.integration_scheme,
            inputs=clipped(inputs, chain=self.chain),
            positions=rollouts_of(initial_state.positions(), count=rollout_count),
            velocities=rollouts_of(initial_state.velocities(), count=rollout_count),
            mount=self._mount_frames(horizon=horizon).evaluations,
            tips=self.tip_wrench.sequence(horizon=horizon),
        )

    def _mount_frames(self, *, horizon: int) -> MountFrames:
        return self.chain.mount.mount_frames(
            horizon=horizon, integration_scheme=self.integration_scheme
        )

    def _assert_matches(self, states: NumPySerialStateBatch) -> None:
        assert_coordinate_count(
            expected=self.chain.coordinate_count,
            found=states.coordinate_count,
            name="state batch",
        )


def integrated_chain(
    *,
    chain: NumPySerialChain,
    integration_scheme: NumPySerialIntegrationScheme,
    inputs: Float[Array, "T D M"],
    positions: Float[Array, "D M"],
    velocities: Float[Array, "D M"],
    mount: Frame,
    tips: Wrench,
) -> Integration:
    def accelerations(
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        *,
        time_step: int,
        evaluation: int,
    ) -> Float[Array, "D M"]:
        return accelerations_of(
            chain=chain,
            mount=frame_at(mount, time_step=time_step, evaluation=evaluation),
            positions=positions,
            velocities=velocities,
            inputs=inputs[time_step],
            tip=wrench_at(tips, time_step=time_step),
        )

    return integration_scheme.integrate(
        positions=positions,
        velocities=velocities,
        horizon=inputs.shape[0],
        accelerations=accelerations,
    )


def motion_of(
    *,
    chain: NumPySerialChain,
    integration: Integration,
    mount: Frame,
    integration_scheme: NumPySerialIntegrationScheme,
    link: int,
) -> NumPySerialMotion:
    motion = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions, axis=2),
        velocities=per_coordinate(integration.velocities, axis=2),
        accelerations=per_coordinate(integration.accelerations, axis=2),
    )[link]

    return NumPySerialMotion.create(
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


def joint_wrench_sequence(
    *,
    chain: NumPySerialChain,
    integration: Integration,
    mount: Frame,
    tips: Wrench,
    integration_scheme: NumPySerialIntegrationScheme,
    joint: int,
) -> NumPySerialWrenchSequence:
    wrench = joint_wrenches(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions, axis=2),
        velocities=per_coordinate(integration.velocities, axis=2),
        accelerations=per_coordinate(integration.accelerations, axis=2),
        tip=Wrench(*(component[:, None, None] for component in tips)),
    )[joint]

    return NumPySerialWrenchSequence.create(
        force_x=integration_scheme.step_mean(wrench.force_x)[:, 0],
        force_y=integration_scheme.step_mean(wrench.force_y)[:, 0],
        moment=integration_scheme.step_mean(wrench.moment)[:, 0],
    )


def initial_value(values: Float[Array, "T S 1"]) -> float:
    return float(values[0, 0, 0])


def rollouts_of(values: Float[Array, " D"], *, count: int) -> Float[Array, "D M"]:
    return np.tile(values[:, None], (1, count))


def per_coordinate(
    values: Float[Array, "..."], *, axis: int
) -> list[Float[Array, "..."]]:
    return list(np.moveaxis(values, axis, 0))
