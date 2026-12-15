from typing import Sequence
from itertools import pairwise
from dataclasses import dataclass, replace

from faran.types import (
    Array,
    NumPyControlInputBatch,
    NumPyPlanarPoseCoordinates,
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
from faran.states import NumPySimpleControlInputBatch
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
from faran.models.serial.basic.chain import NumPySerialChain, NumPySerialMount, clipped
from faran.models.serial.basic.dynamics import (
    accelerations_of,
    equilibrium_efforts,
    joint_wrenches,
)
from faran.models.serial.basic.energy import (
    NumPyEnergyBatch,
    NumPyEnergySequence,
    energy_of,
    energy_sequence_from,
)
from faran.models.serial.basic.frames import (
    Frame,
    MountFrames,
    RolloutValues,
    frame_at,
)
from faran.models.serial.basic.integration import (
    NumPySerialIntegrationScheme,
    Integration,
)
from faran.models.serial.basic.joints import NumPySerialLink
from faran.models.serial.basic.kinematics import mount_and_link_frames
from faran.models.serial.basic.momentum import (
    NumPyPlanarMomentumBatch,
    NumPyPlanarMomentumSequence,
    momentum_of,
    momentum_sequence_from,
)
from faran.models.serial.basic.mount import (
    NumPySerialMotion,
    NumPySerialMovingMount,
)
from faran.models.serial.basic.split import (
    NumPySerialSplit,
    NumPySerialSplitDescription,
    NumPySerialSplitter,
    NumPySerialCombiner,
)
from faran.models.serial.basic.pose import (
    NumPySerialPoses,
    poses_of,
    pose_sequence_from,
)
from faran.models.serial.basic.velocity import (
    NumPySerialVelocities,
    velocities_of,
    velocity_sequence_from,
)
from faran.models.serial.basic.spatial import wrench_at, Wrench
from faran.models.serial.basic.states import (
    NumPySerialState,
    NumPySerialStateSequence,
    NumPySerialStateBatch,
    NumPySerialControlInputSequence,
)
from faran.models.serial.basic.tip import (
    NumPySerialWrenchSequence,
    NumPySerialTip,
    NumPySerialLoadedTip,
)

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

    Each link is attached to the previous link by a revolute or prismatic joint. The
    inputs have one effort per joint, as `NumPySerialControlInputSequence` does, and
    each effort is clipped to the effort limits of the joint.
    """

    mount: NumPySerialMount
    links: tuple[NumPySerialLink, ...]
    tip: NumPySerialTip
    gravity: float
    integration_scheme: NumPySerialIntegrationScheme

    @staticmethod
    def create(
        *,
        mount: NumPySerialMount,
        links: Sequence[NumPySerialLink],
        tip: NumPySerialTip,
        gravity: float,
        integration_scheme: NumPySerialIntegrationScheme,
    ) -> "NumPySerialModel":
        """Creates a serial chain model.

        Args:
            mount: What the first joint attaches the chain to.
            links: The links from the mount outward. The chain needs at least one link.
            tip: The wrench on the last link.
            gravity: Gravitational acceleration, in m/s².
            integration_scheme: Integrates the motion of the chain over each time step.
        """
        assert len(links) > 0, "A serial chain needs at least one link."

        return NumPySerialModel(
            mount=mount,
            links=tuple(links),
            tip=tip,
            gravity=gravity,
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

    @property
    def pose(
        self,
    ) -> SerialPointQuantity[
        NumPySerialState,
        NumPySerialStateSequence,
        NumPySerialStateBatch,
        PlanarPose,
        NumPyPlanarPoseCoordinates,
        NumPySerialPoses,
    ]:
        """The pose of a point on a link, in the world frame."""
        return PointQuantity(
            measure=self._pose,
            of_states=NumPySerialStateSequence.of_states,
            batched=NumPySerialStateSequence.batched,
            sequence_from=pose_sequence_from,
            value_from=pose_from,
        )

    def _pose(
        self,
        states: NumPySerialStateBatch,
        *,
        link: int,
        point: PlanarPoint,
    ) -> NumPySerialPoses:
        self._assert_is_link(link)
        self._assert_matches(states)

        return poses_of(
            chain=self._chain,
            positions=per_coordinate(states.positions()),
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            link=link,
            point=point,
        )

    @property
    def velocity(
        self,
    ) -> SerialPointQuantity[
        NumPySerialState,
        NumPySerialStateSequence,
        NumPySerialStateBatch,
        PlanarVelocity,
        NumPyPlanarPoseCoordinates,
        NumPySerialVelocities,
    ]:
        """The velocity of a point on a link, in the world frame."""
        return PointQuantity(
            measure=self._velocity,
            of_states=NumPySerialStateSequence.of_states,
            batched=NumPySerialStateSequence.batched,
            sequence_from=velocity_sequence_from,
            value_from=velocity_from,
        )

    def _velocity(
        self,
        states: NumPySerialStateBatch,
        *,
        link: int,
        point: PlanarPoint,
    ) -> NumPySerialVelocities:
        self._assert_is_link(link)
        self._assert_matches(states)

        return velocities_of(
            chain=self._chain,
            positions=per_coordinate(states.positions()),
            velocities=per_coordinate(states.velocities()),
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            link=link,
            point=point,
        )

    @property
    def energy(
        self,
    ) -> SerialChainQuantity[
        NumPySerialState,
        NumPySerialStateSequence,
        NumPySerialStateBatch,
        Energy,
        NumPyEnergySequence,
        NumPyEnergyBatch,
    ]:
        """The kinetic and potential energy of the chain."""
        return ChainQuantity(
            measure=self._energy,
            of_states=NumPySerialStateSequence.of_states,
            batched=NumPySerialStateSequence.batched,
            sequence_from=energy_sequence_from,
            value_from=energy_from,
        )

    def _energy(self, states: NumPySerialStateBatch) -> NumPyEnergyBatch:
        self._assert_matches(states)

        return energy_of(
            chain=self._chain,
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            positions=per_coordinate(states.positions()),
            velocities=per_coordinate(states.velocities()),
        )

    @property
    def momentum(
        self,
    ) -> SerialChainQuantity[
        NumPySerialState,
        NumPySerialStateSequence,
        NumPySerialStateBatch,
        PlanarMomentum,
        NumPyPlanarMomentumSequence,
        NumPyPlanarMomentumBatch,
    ]:
        """The linear momentum of the chain."""
        return ChainQuantity(
            measure=self._momentum,
            of_states=NumPySerialStateSequence.of_states,
            batched=NumPySerialStateSequence.batched,
            sequence_from=momentum_sequence_from,
            value_from=momentum_from,
        )

    def _momentum(self, states: NumPySerialStateBatch) -> NumPyPlanarMomentumBatch:
        self._assert_matches(states)

        return momentum_of(
            chain=self._chain,
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            positions=per_coordinate(states.positions()),
            velocities=per_coordinate(states.velocities()),
        )

    def motion(
        self,
        inputs: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
        *,
        link: int,
    ) -> NumPySerialMotion:
        """Returns the motion of the origin of the frame of a link over the simulated
        inputs. Link 0 is the mount and link k is the k-th link from the mount. The
        acceleration of each time step is the mean over the substeps of the time step.
        """
        self._assert_is_link(link)

        return motion_of(
            chain=self._chain,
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
        """Returns the wrench that link k + 1 exerts on link k at joint k, over the
        simulated inputs. Link 0 is the mount. The force is given in the world frame.
        The moment is about the origin of joint k. The wrench of each time step is the
        mean over the substeps of the time step."""
        assert 0 <= joint < len(self.links), (
            f"The joint must be one of the chain's joints. Expected 0 to "
            f"{len(self.links) - 1}, found {joint}."
        )

        return joint_wrench_sequence(
            chain=self._chain,
            integration=self._integrate(inputs.array[..., None], initial_state),
            mount=self._mount_frames(horizon=inputs.horizon).evaluations,
            tips=self.tip.sequence(horizon=inputs.horizon),
            integration_scheme=self.integration_scheme,
            joint=joint,
        )

    def joint_wrench(
        self,
        inputs: NumPySerialControlInputSequence,
        initial_state: NumPySerialState,
        *,
        joint: int,
    ) -> PlanarWrench:
        """Returns the wrench that link k + 1 exerts on link k at joint k, while the first
        input is simulated. Link 0 is the mount. The force is given in the world frame.
        The moment is about the origin of joint k. The wrench is the mean over the
        substeps of the first time step."""
        first_input = inputs.similar(array=inputs.array[:1])

        return wrench_from(self.joint_wrenches(first_input, initial_state, joint=joint))

    def equilibrium_inputs(
        self, state: NumPySerialState, *, horizon: int
    ) -> NumPySerialControlInputSequence:
        """Returns the joint efforts that hold the joints at rest at the positions of
        the state, in each time step of the horizon."""
        return equilibrium_input_sequence(
            chain=self._chain,
            positions=state.positions(),
            mount=self._mount_frames(horizon=horizon).step_ends,
            tips=self.tip.sequence(horizon=horizon),
        )

    def split(
        self, *descriptions: NumPySerialSplitDescription
    ) -> NumPySerialSplit["NumPySerialModel"]:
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

        return NumPySerialSplit(
            splitter=NumPySerialSplitter(subchains=subchains),
            combiner=NumPySerialCombiner(subchain_count=len(subchains)),
        )

    @property
    def _chain(self) -> NumPySerialChain:
        return NumPySerialChain(
            links=self.links, tip_point=self.tip.point, gravity=self.gravity
        )

    def _integrate(
        self, inputs: Float[Array, "T D_u M"], initial_state: NumPySerialState
    ) -> Integration:
        chain = self._chain
        assert inputs.shape[1] == chain.coordinate_count, (
            f"The inputs must have one value per joint of the chain. Expected "
            f"{chain.coordinate_count}, found {inputs.shape[1]}."
        )
        assert initial_state.coordinate_count == chain.coordinate_count, (
            f"The state must have one value per joint of the chain. Expected "
            f"{chain.coordinate_count}, found {initial_state.coordinate_count}."
        )
        horizon, _, rollout_count = inputs.shape

        return integrated_chain(
            chain=chain,
            integration_scheme=self.integration_scheme,
            inputs=clipped(inputs, chain=chain),
            positions=rollouts_of(initial_state.positions(), count=rollout_count),
            velocities=rollouts_of(initial_state.velocities(), count=rollout_count),
            mount=self._mount_frames(horizon=horizon).evaluations,
            tips=self.tip.sequence(horizon=horizon),
        )

    def _mount_frames(self, *, horizon: int) -> MountFrames:
        return self.mount.mount_frames(
            horizon=horizon, integration_scheme=self.integration_scheme
        )

    def _subchain_mounts(
        self, descriptions: Sequence[NumPySerialSplitDescription]
    ) -> tuple[NumPySerialMount, ...]:
        return (
            self.mount,
            *(
                NumPySerialMovingMount.create(
                    motion=description.mount_motion, point=description.mount_point
                )
                for description in descriptions
            ),
        )

    def _subchain_tips(
        self, descriptions: Sequence[NumPySerialSplitDescription]
    ) -> tuple[NumPySerialTip, ...]:
        return (
            *(
                NumPySerialLoadedTip.create(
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

    def _assert_matches(self, states: NumPySerialStateBatch) -> None:
        assert states.coordinate_count == len(self.links), (
            f"The state batch must have one value per joint of the chain. Expected "
            f"{len(self.links)}, found {states.coordinate_count}."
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
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
    )[link]

    return NumPySerialMotion(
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


def joint_wrench_sequence(
    *,
    chain: NumPySerialChain,
    integration: Integration,
    mount: Frame,
    tips: Wrench,
    integration_scheme: NumPySerialIntegrationScheme,
    joint: int,
) -> NumPySerialWrenchSequence:
    wrench_on_next_link = joint_wrenches(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
        tip=Wrench(*(element[:, None, None] for element in tips)),
    )[joint]
    wrench = Wrench(*(-element for element in wrench_on_next_link))

    return NumPySerialWrenchSequence.create(
        force_x=integration_scheme.step_mean(wrench.force_x)[:, 0],
        force_y=integration_scheme.step_mean(wrench.force_y)[:, 0],
        moment=integration_scheme.step_mean(wrench.moment)[:, 0],
    )


def equilibrium_input_sequence(
    *,
    chain: NumPySerialChain,
    positions: Float[Array, " D"],
    mount: Frame,
    tips: Wrench,
) -> NumPySerialControlInputSequence:
    horizon = tips.force_x.shape[0]
    efforts = equilibrium_efforts(
        chain=chain,
        mount=mount,
        positions=[np.full((horizon, 1), position) for position in positions],
        tip=Wrench(*(element[:, None] for element in tips)),
    )

    return NumPySerialControlInputSequence.create(
        efforts=np.stack(efforts, axis=-1)[:, 0]
    )


def initial_value(values: Float[Array, "T S 1"]) -> float:
    return float(values[0, 0, 0])


def rollouts_of(values: Float[Array, " D"], *, count: int) -> Float[Array, "D M"]:
    return np.tile(values[:, None], (1, count))


def per_coordinate(
    values: Float[Array, " T D M"] | Float[Array, " T S D M"],
) -> list[RolloutValues]:
    return list(np.moveaxis(values, -2, 0))
