from typing import Sequence
from dataclasses import dataclass, replace

from faran.types import (
    SerialMotionProvider,
    SerialTipWrenchProvider,
    Array,
    NumPyControlInputBatch,
    SerialModel,
    PlanarPoint,
    PlanarPose,
)
from faran.states import NumPySimpleControlInputBatch
from faran.models.serial.common import (
    assert_are_split_joints,
    joint_ranges_split_at,
)
from faran.models.serial.basic.chain import NumPySerialChain, NumPySerialMount, clipped
from faran.models.serial.basic.dynamics import accelerations_of, joint_wrenches
from faran.models.serial.basic.energy import NumPySerialEnergy, energy_of
from faran.models.serial.basic.frames import (
    Frame,
    MountFrames,
    RolloutValues,
    frame_at,
    offset_by,
)
from faran.models.serial.basic.integration import (
    NumPySerialIntegrationScheme,
    Integration,
)
from faran.models.serial.basic.joints import NumPySerialLink
from faran.models.serial.basic.kinematics import mount_and_link_frames
from faran.models.serial.basic.momentum import NumPySerialMomentum, momentum_of
from faran.models.serial.basic.mount import (
    NumPySerialMotion,
    NumPySerialMovingMount,
)
from faran.models.serial.basic.split import NumPySerialSplit
from faran.models.serial.basic.pose import NumPySerialPoses, poses_of
from faran.models.serial.basic.velocity import (
    NumPySerialVelocities,
    velocities_of,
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
    NumPySerialTipWrench,
    NumPySerialProvidedTipWrench,
    NumPySerialReactionWrench,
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

    Each link is attached to its parent by a revolute or prismatic joint. The inputs
    hold one effort per joint, as `NumPySerialControlInputSequence` does, and are
    clipped to their limits.
    """

    mount: NumPySerialMount
    links: tuple[NumPySerialLink, ...]
    tip_wrench: NumPySerialTipWrench
    gravity: float
    integration_scheme: NumPySerialIntegrationScheme

    @staticmethod
    def create(
        *,
        mount: NumPySerialMount,
        links: Sequence[NumPySerialLink],
        tip_wrench: NumPySerialTipWrench,
        gravity: float,
        integration_scheme: NumPySerialIntegrationScheme,
    ) -> "NumPySerialModel":
        """Creates a serial chain model.

        Args:
            mount: What the first joint attaches the chain to.
            links: The links from the mount outward. The chain needs at least one link.
            tip_wrench: The wrench applied to the last link.
            gravity: Gravitational acceleration, in m/s².
            integration_scheme: Integrates the motion of the chain over each time step.
        """
        assert len(links) > 0, "A serial chain needs at least one link."

        return NumPySerialModel(
            mount=mount,
            links=tuple(links),
            tip_wrench=tip_wrench,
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

    def pose(
        self,
        states: NumPySerialStateBatch,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> NumPySerialPoses:
        """Returns the pose of a point on a link after each time step. Link 0 is the
        mount and link k is the k-th link from the mount. The point is given in the
        frame of the link, in m."""
        self._assert_is_link(link)
        self._assert_matches(states)

        return poses_of(
            chain=self._chain,
            positions=per_coordinate(states.positions()),
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            link=link,
            point=point,
        )

    def velocity(
        self,
        states: NumPySerialStateBatch,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> NumPySerialVelocities:
        """Returns the velocity of a point on a link after each time step, in the world
        frame. Link 0 is the mount and link k is the k-th link from the mount. The
        point is given in the frame of the link, in m."""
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

    def energy(self, states: NumPySerialStateBatch) -> NumPySerialEnergy:
        """Returns the energy of the chain after each time step, including the motion
        of a moving mount."""
        self._assert_matches(states)

        return energy_of(
            chain=self._chain,
            mount=self._mount_frames(horizon=states.horizon).step_ends,
            positions=per_coordinate(states.positions()),
            velocities=per_coordinate(states.velocities()),
        )

    def momentum(self, states: NumPySerialStateBatch) -> NumPySerialMomentum:
        """Returns the linear momentum of the chain after each time step, including the
        motion of a moving mount."""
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
        point: tuple[float, float] = (0.0, 0.0),
    ) -> NumPySerialMotion:
        """Returns the motion of a point on the mount or a link over the simulated
        inputs. Link 0 is the mount and link k is the k-th link from the mount. The
        point is given in the frame of the link, in m. The acceleration of each time
        step is the integration scheme's mean over the time step."""
        self._assert_is_link(link)

        return motion_of(
            chain=self._chain,
            integration=self._integrate(inputs.array[..., None], initial_state),
            mount=self._mount_frames(horizon=inputs.horizon).evaluations,
            integration_scheme=self.integration_scheme,
            link=link,
            point=point,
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
        assert 0 <= joint < len(self.links), (
            f"The joint must be one of the chain's joints. Expected 0 to "
            f"{len(self.links) - 1}, found {joint}."
        )

        return joint_wrench_sequence(
            chain=self._chain,
            integration=self._integrate(inputs.array[..., None], initial_state),
            mount=self._mount_frames(horizon=inputs.horizon).evaluations,
            tips=self.tip_wrench.sequence(horizon=inputs.horizon),
            integration_scheme=self.integration_scheme,
            joint=joint,
        )

    def split(
        self,
        *,
        joints: Sequence[int],
        joint_wrenches: Sequence[SerialTipWrenchProvider[NumPySerialWrenchSequence]],
        mount_motions: Sequence[SerialMotionProvider[NumPySerialMotion]],
    ) -> NumPySerialSplit:
        """Splits the chain at joints into parts, which are simulated separately. The
        mount of each part after the first is at the joint where the part begins, with
        the angle of the link before the joint.

        Args:
            joints: The first joint of each part after the first, in increasing order.
                Joint 0 attaches the first link to the mount, so each joint is between 1
                and the last joint.
            joint_wrenches: Provide, for each joint, the wrench that the part before the
                joint exerts on the part after the joint, in the form of the wrench that
                `joint_wrenches(joint=joint)` returns. The reaction acts on the part
                before the joint.
            mount_motions: Provide, for each joint, the motion of the mount of the part
                after the joint, in the form of the motion that
                `motion(link=joint, point=point)` returns for the matching point in
                `split.mount_points`.
        """
        assert_are_split_joints(joints, link_count=len(self.links))
        assert len(joint_wrenches) == len(joints) == len(mount_motions), (
            f"Each split joint needs one joint wrench and one mount motion. Expected "
            f"{len(joints)} of each, found {len(joint_wrenches)} joint wrenches and "
            f"{len(mount_motions)} mount motions."
        )

        mount_points = tuple(self._mount_point_at(joint) for joint in joints)
        mounts = self._part_mounts(mount_motions)
        tip_wrenches = self._part_tip_wrenches(joint_wrenches, mount_points)

        return NumPySerialSplit(
            parts=tuple(
                replace(
                    self,
                    mount=mount,
                    links=self._part_links(start=start, end=end),
                    tip_wrench=tip_wrench,
                )
                for (start, end), mount, tip_wrench in zip(
                    joint_ranges_split_at(joints, link_count=len(self.links)),
                    mounts,
                    tip_wrenches,
                )
            ),
            mount_points=mount_points,
        )

    @property
    def time_step_size(self) -> float:
        return self.integration_scheme.time_step_size

    @property
    def _chain(self) -> NumPySerialChain:
        return NumPySerialChain(
            links=self.links, tip_point=self.tip_wrench.point, gravity=self.gravity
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
            tips=self.tip_wrench.sequence(horizon=horizon),
        )

    def _mount_frames(self, *, horizon: int) -> MountFrames:
        return self.mount.mount_frames(
            horizon=horizon, integration_scheme=self.integration_scheme
        )

    def _mount_point_at(self, joint: int) -> PlanarPoint:
        origin = self.links[joint].joint.origin

        return PlanarPoint.of(x=origin.x, y=origin.y)

    def _part_mounts(
        self, mount_motions: Sequence[SerialMotionProvider[NumPySerialMotion]]
    ) -> tuple[NumPySerialMount, ...]:
        return (
            self.mount,
            *(NumPySerialMovingMount.create(motion=motion) for motion in mount_motions),
        )

    def _part_tip_wrenches(
        self,
        joint_wrenches: Sequence[SerialTipWrenchProvider[NumPySerialWrenchSequence]],
        mount_points: Sequence[PlanarPoint],
    ) -> tuple[NumPySerialTipWrench, ...]:
        return (
            *(
                NumPySerialProvidedTipWrench.create(
                    NumPySerialReactionWrench(wrench), point=point
                )
                for wrench, point in zip(joint_wrenches, mount_points)
            ),
            self.tip_wrench,
        )

    def _part_links(self, *, start: int, end: int) -> tuple[NumPySerialLink, ...]:
        if start == 0:
            return self.links[:end]

        first = self.links[start]
        mounted_first = replace(
            first,
            joint=first.joint.relocated(PlanarPose.of(angle=first.joint.origin.angle)),
        )

        return (mounted_first, *self.links[start + 1 : end])

    def _assert_is_link(self, link: int) -> None:
        assert 0 <= link <= len(self.links), (
            f"The link must be the mount or one of the chain's links. Expected 0 to "
            f"{len(self.links)}, found {link}."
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
    point: tuple[float, float],
) -> NumPySerialMotion:
    link_frame = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
    )[link]
    motion = offset_by(link_frame, offset=point)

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
    wrench = joint_wrenches(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
        tip=Wrench(*(element[:, None, None] for element in tips)),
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
    values: Float[Array, " T D M"] | Float[Array, " T S D M"],
) -> list[RolloutValues]:
    return list(np.moveaxis(values, -2, 0))
