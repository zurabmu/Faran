from typing import Sequence
from itertools import pairwise
from dataclasses import dataclass, replace

from faran.types import (
    JaxControlInputBatch,
    JaxTransition,
    JaxTransitionModel,
    JaxPlanarPoseCoordinates,
    SerialModel,
    SerialPointQuantity,
    SerialChainQuantity,
    PlanarPose,
    PlanarVelocity,
    PlanarWrench,
    PlanarMomentum,
    Energy,
    PlanarPoint,
)
from faran.states import JaxSimpleControlInputBatch
from faran.models.serial.common import (
    PointQuantity,
    ChainQuantity,
    pose_from,
    velocity_from,
    wrench_from,
    energy_from,
    momentum_from,
    joint_ranges_split_at,
)
from faran.models.serial.accelerated.chain import JaxSerialChain, JaxSerialMount
from faran.models.serial.accelerated.dynamics import (
    equilibrium_efforts,
    joint_wrenches,
)
from faran.models.serial.accelerated.energy import (
    JaxEnergyBatch,
    JaxEnergySequence,
    energy_of,
    energy_sequence_from,
)
from faran.models.serial.accelerated.frames import (
    Frame,
    MountFrames,
    RolloutValues,
)
from faran.models.serial.accelerated.integration import (
    JaxSerialIntegrationScheme,
    Integration,
)
from faran.models.serial.accelerated.joints import JaxSerialLink
from faran.models.serial.accelerated.kinematics import mount_and_link_frames
from faran.models.serial.accelerated.momentum import (
    JaxPlanarMomentumBatch,
    JaxPlanarMomentumSequence,
    momentum_of,
    momentum_sequence_from,
)
from faran.models.serial.accelerated.mount import (
    JaxSerialMotion,
    JaxSerialMovingMount,
)
from faran.models.serial.accelerated.split import (
    JaxSerialSplit,
    JaxSerialSplitDescription,
    JaxSerialSplitter,
    JaxSerialCombiner,
)
from faran.models.serial.accelerated.pose import (
    JaxSerialPoses,
    poses_of,
    pose_sequence_from,
)
from faran.models.serial.accelerated.velocity import (
    JaxSerialVelocities,
    velocities_of,
    velocity_sequence_from,
)
from faran.models.serial.accelerated.simulation import integrated_rollouts
from faran.models.serial.accelerated.spatial import Wrench
from faran.models.serial.accelerated.states import (
    JaxSerialState,
    JaxSerialStateSequence,
    JaxSerialStateBatch,
    JaxSerialControlInputSequence,
)
from faran.models.serial.accelerated.tip import (
    JaxSerialWrenchSequence,
    JaxSerialTip,
    JaxSerialLoadedTip,
)
from faran.models.serial.accelerated.transition import JaxSerialTransition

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
    ],
    JaxTransitionModel[JaxSerialStateBatch, JaxControlInputBatch],
):
    """Planar serial chain of links on a mount, with gravity along -y.

    Each link is attached to the previous link by a revolute or prismatic joint. The
    inputs have one effort per joint, as `JaxSerialControlInputSequence` does, and
    each effort is clipped to the effort limits of the joint.
    """

    mount: JaxSerialMount
    links: tuple[JaxSerialLink, ...]
    tip: JaxSerialTip
    gravity: float
    integration_scheme: JaxSerialIntegrationScheme

    @staticmethod
    def create(
        *,
        mount: JaxSerialMount,
        links: Sequence[JaxSerialLink],
        tip: JaxSerialTip,
        gravity: float,
        integration_scheme: JaxSerialIntegrationScheme,
    ) -> "JaxSerialModel":
        """Creates a serial chain model.

        Args:
            mount: What the first joint attaches the chain to.
            links: The links from the mount outward. The chain needs at least one link.
            tip: The wrench on the last link.
            gravity: Gravitational acceleration, in m/s².
            integration_scheme: Integrates the motion of the chain over each time step.
        """
        assert len(links) > 0, "A serial chain needs at least one link."

        return JaxSerialModel(
            mount=mount,
            links=tuple(links),
            tip=tip,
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

    def transition(
        self, *, horizon: int
    ) -> JaxTransition[JaxSerialStateBatch, JaxControlInputBatch]:
        """Returns the transition function of the model for a horizon of `horizon`
        time steps.
        Fails when the motion of a moving mount or the tip wrench covers fewer time
        steps."""
        return JaxSerialTransition(
            mount=self._mount_frames(horizon=horizon).evaluations,
            tips=self.tip.sequence(horizon=horizon),
            chain=self._chain,
            integration_scheme=self.integration_scheme,
        )

    @property
    def pose(
        self,
    ) -> SerialPointQuantity[
        JaxSerialState,
        JaxSerialStateSequence,
        JaxSerialStateBatch,
        PlanarPose,
        JaxPlanarPoseCoordinates,
        JaxSerialPoses,
    ]:
        """The pose of a point on a link, in the world frame."""
        return PointQuantity(
            measure=self._pose,
            of_states=JaxSerialStateSequence.of_states,
            batched=JaxSerialStateSequence.batched,
            sequence_from=pose_sequence_from,
            value_from=pose_from,
        )

    def _pose(
        self,
        states: JaxSerialStateBatch,
        *,
        link: int,
        point: PlanarPoint,
    ) -> JaxSerialPoses:
        self._assert_is_link(link)
        self._assert_matches(states)

        return poses_of(
            states.positions_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
            link=link,
            point=point,
        )

    @property
    def velocity(
        self,
    ) -> SerialPointQuantity[
        JaxSerialState,
        JaxSerialStateSequence,
        JaxSerialStateBatch,
        PlanarVelocity,
        JaxPlanarPoseCoordinates,
        JaxSerialVelocities,
    ]:
        """The velocity of a point on a link, in the world frame."""
        return PointQuantity(
            measure=self._velocity,
            of_states=JaxSerialStateSequence.of_states,
            batched=JaxSerialStateSequence.batched,
            sequence_from=velocity_sequence_from,
            value_from=velocity_from,
        )

    def _velocity(
        self,
        states: JaxSerialStateBatch,
        *,
        link: int,
        point: PlanarPoint,
    ) -> JaxSerialVelocities:
        self._assert_is_link(link)
        self._assert_matches(states)

        return velocities_of(
            states.positions_array,
            states.velocities_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
            link=link,
            point=point,
        )

    @property
    def energy(
        self,
    ) -> SerialChainQuantity[
        JaxSerialState,
        JaxSerialStateSequence,
        JaxSerialStateBatch,
        Energy,
        JaxEnergySequence,
        JaxEnergyBatch,
    ]:
        """The kinetic and potential energy of the chain."""
        return ChainQuantity(
            measure=self._energy,
            of_states=JaxSerialStateSequence.of_states,
            batched=JaxSerialStateSequence.batched,
            sequence_from=energy_sequence_from,
            value_from=energy_from,
        )

    def _energy(self, states: JaxSerialStateBatch) -> JaxEnergyBatch:
        self._assert_matches(states)

        return energy_of(
            states.positions_array,
            states.velocities_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
        )

    @property
    def momentum(
        self,
    ) -> SerialChainQuantity[
        JaxSerialState,
        JaxSerialStateSequence,
        JaxSerialStateBatch,
        PlanarMomentum,
        JaxPlanarMomentumSequence,
        JaxPlanarMomentumBatch,
    ]:
        """The linear momentum of the chain."""
        return ChainQuantity(
            measure=self._momentum,
            of_states=JaxSerialStateSequence.of_states,
            batched=JaxSerialStateSequence.batched,
            sequence_from=momentum_sequence_from,
            value_from=momentum_from,
        )

    def _momentum(self, states: JaxSerialStateBatch) -> JaxPlanarMomentumBatch:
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
        """Returns the motion of the origin of the frame of a link over the simulated
        inputs. Link 0 is the mount and link k is the k-th link from the mount."""
        self._assert_is_link(link)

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
        """Returns the wrench that link k + 1 exerts on link k at joint k, over the
        simulated inputs. Link 0 is the mount. The force is given in the world frame.
        The moment is about the origin of joint k."""
        assert 0 <= joint < len(self.links), (
            f"The joint must be one of the chain's joints. Expected 0 to "
            f"{len(self.links) - 1}, found {joint}."
        )

        return joint_wrench_sequence(
            self._integrate(inputs.array[..., None], initial_state),
            self._mount_frames(horizon=inputs.horizon).evaluations,
            self.tip.sequence(horizon=inputs.horizon),
            chain=self._chain,
            integration_scheme=self.integration_scheme,
            joint=joint,
        )

    def joint_wrench(
        self,
        inputs: JaxSerialControlInputSequence,
        initial_state: JaxSerialState,
        *,
        joint: int,
    ) -> PlanarWrench:
        """Returns the wrench that link k + 1 exerts on link k at joint k, while the first
        input is simulated. Link 0 is the mount. The force is given in the world frame.
        The moment is about the origin of joint k."""
        first_input = inputs.similar(array=inputs.array[:1])

        return wrench_from(self.joint_wrenches(first_input, initial_state, joint=joint))

    def equilibrium_inputs(
        self, state: JaxSerialState, *, horizon: int
    ) -> JaxSerialControlInputSequence:
        """Returns the joint efforts that hold the joints at rest at the positions of
        the state, in each time step of the horizon."""
        return equilibrium_input_sequence(
            state.array[: self._chain.coordinate_count],
            self._mount_frames(horizon=horizon).step_ends,
            self.tip.sequence(horizon=horizon),
            chain=self._chain,
        )

    def split(
        self, *descriptions: JaxSerialSplitDescription
    ) -> JaxSerialSplit["JaxSerialModel"]:
        """Splits the chain into subchains at the joints of the descriptions.

        Each joint can be split once.
        """
        ordered = sorted(descriptions, key=lambda description: description.joint)
        joints = [description.joint for description in ordered]
        self._assert_are_split_joints(joints)

        subchains = tuple(
            replace(
                self,
                mount=mount,
                links=self.links[start:end],
                tip=tip,
            )
            for (start, end), mount, tip in zip(
                joint_ranges_split_at(joints, link_count=len(self.links)),
                self._subchain_mounts(ordered),
                self._subchain_tips(ordered),
            )
        )

        return JaxSerialSplit(
            splitter=JaxSerialSplitter(subchains=subchains),
            combiner=JaxSerialCombiner(subchain_count=len(subchains)),
        )

    @property
    def _chain(self) -> JaxSerialChain:
        return JaxSerialChain(
            links=self.links, tip_point=self.tip.point, gravity=self.gravity
        )

    def _integrate(
        self, inputs: Float[JaxArray, "T D_u M"], initial_state: JaxSerialState
    ) -> Integration:
        chain = self._chain
        coordinate_count = chain.coordinate_count
        assert inputs.shape[1] == coordinate_count, (
            f"The inputs must have one value per joint of the chain. Expected "
            f"{coordinate_count}, found {inputs.shape[1]}."
        )
        assert initial_state.coordinate_count == coordinate_count, (
            f"The state must have one value per joint of the chain. Expected "
            f"{coordinate_count}, found {initial_state.coordinate_count}."
        )
        horizon = inputs.shape[0]

        return integrated_chain(
            inputs,
            initial_state.array[:coordinate_count],
            initial_state.array[coordinate_count:],
            self._mount_frames(horizon=horizon).evaluations,
            self.tip.sequence(horizon=horizon),
            chain=chain,
            integration_scheme=self.integration_scheme,
        )

    def _mount_frames(self, *, horizon: int) -> MountFrames:
        return self.mount.mount_frames(
            horizon=horizon, integration_scheme=self.integration_scheme
        )

    def _subchain_mounts(
        self, descriptions: Sequence[JaxSerialSplitDescription]
    ) -> tuple[JaxSerialMount, ...]:
        return (
            self.mount,
            *(
                JaxSerialMovingMount.create(
                    motion=description.mount_motion, point=description.mount_point
                )
                for description in descriptions
            ),
        )

    def _subchain_tips(
        self, descriptions: Sequence[JaxSerialSplitDescription]
    ) -> tuple[JaxSerialTip, ...]:
        return (
            *(
                JaxSerialLoadedTip.create(
                    wrench=description.tip_wrench,
                    point=self._origin_point_of(description.joint),
                )
                for description in descriptions
            ),
            self.tip,
        )

    def _origin_point_of(self, joint: int) -> PlanarPoint:
        origin = self.links[joint].joint.origin

        return PlanarPoint.of(x=origin.x, y=origin.y)

    def _assert_are_split_joints(self, ordered_joints: Sequence[int]) -> None:
        distinct = all(earlier < later for earlier, later in pairwise(ordered_joints))
        inside_chain = all(0 < joint < len(self.links) for joint in ordered_joints)

        assert distinct and inside_chain, (
            f"Each joint can be split once, and joint 0 cannot be split. Expected "
            f"distinct joints from 1 to {len(self.links) - 1}, found "
            f"{list(ordered_joints)}."
        )

    def _assert_is_link(self, link: int) -> None:
        assert 0 <= link <= len(self.links), (
            f"The link must be a link of the chain. Expected 0 to {len(self.links)}, "
            f"found {link}."
        )

    def _assert_matches(self, states: JaxSerialStateBatch) -> None:
        assert states.coordinate_count == len(self.links), (
            f"The state batch must have one value per joint of the chain. Expected "
            f"{len(self.links)}, found {states.coordinate_count}."
        )


@jax.jit(static_argnames=("chain",))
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
    rollout_count = inputs.shape[2]

    return integrated_rollouts(
        inputs=inputs,
        positions=rollouts_of(initial_positions, count=rollout_count),
        velocities=rollouts_of(initial_velocities, count=rollout_count),
        mount=mount,
        tips=tips,
        chain=chain,
        integration_scheme=integration_scheme,
    )


@jax.jit(static_argnames=("chain", "link"))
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
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
    )[link]

    return JaxSerialMotion(
        x=initial_value(motion.x),
        y=initial_value(motion.y),
        angle=initial_value(motion.angle),
        velocity_x=initial_value(motion.velocity_x),
        velocity_y=initial_value(motion.velocity_y),
        angular_velocity=initial_value(motion.angular_velocity),
        acceleration_x=integration_scheme.step_mean(motion.acceleration_x)[:, 0],
        acceleration_y=integration_scheme.step_mean(motion.acceleration_y)[:, 0],
        angular_acceleration=integration_scheme.step_mean(motion.angular_acceleration)[
            :, 0
        ],
    )


@jax.jit(static_argnames=("chain", "joint"))
def joint_wrench_sequence(
    integration: Integration,
    mount: Frame,
    tips: Wrench,
    *,
    chain: JaxSerialChain,
    integration_scheme: JaxSerialIntegrationScheme,
    joint: int,
) -> JaxSerialWrenchSequence:
    wrench_on_next_link = joint_wrenches(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
        tip=Wrench(*(element[:, None, None] for element in tips)),
    )[joint]
    wrench = Wrench(*(-element for element in wrench_on_next_link))

    return JaxSerialWrenchSequence(
        force_x_array=integration_scheme.step_mean(wrench.force_x)[:, 0],
        force_y_array=integration_scheme.step_mean(wrench.force_y)[:, 0],
        moment_array=integration_scheme.step_mean(wrench.moment)[:, 0],
    )


@jax.jit(static_argnames=("chain",))
def equilibrium_input_sequence(
    positions: Float[JaxArray, " D"],
    mount: Frame,
    tips: Wrench,
    *,
    chain: JaxSerialChain,
) -> JaxSerialControlInputSequence:
    horizon = tips.force_x.shape[0]
    efforts = equilibrium_efforts(
        chain=chain,
        mount=mount,
        positions=[jnp.full((horizon, 1), position) for position in positions],
        tip=Wrench(*(element[:, None] for element in tips)),
    )

    return JaxSerialControlInputSequence(jnp.stack(efforts, axis=-1)[:, 0])


def initial_value(values: Float[JaxArray, "T S 1"]) -> Float[JaxArray, ""]:
    return values[0, 0, 0]


def rollouts_of(values: Float[JaxArray, " D"], *, count: int) -> Float[JaxArray, "D M"]:
    return jnp.tile(values[:, None], (1, count))


def per_coordinate(
    values: Float[JaxArray, " T D M"] | Float[JaxArray, " T S D M"],
) -> list[RolloutValues]:
    return list(jnp.moveaxis(values, -2, 0))
