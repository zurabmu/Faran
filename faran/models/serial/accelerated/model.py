from typing import Sequence
from dataclasses import dataclass, replace

from faran.types import (
    SerialMotionProvider,
    SerialTipWrenchProvider,
    JaxControlInputBatch,
    SerialModel,
    PlanarPoint,
    PlanarPose,
)
from faran.states import JaxSimpleControlInputBatch
from faran.models.serial.common import (
    assert_are_split_joints,
    joint_ranges_split_at,
)
from faran.models.serial.accelerated.chain import (
    JaxSerialChain,
    JaxSerialMount,
    clipped,
)
from faran.models.serial.accelerated.dynamics import accelerations_of, joint_wrenches
from faran.models.serial.accelerated.energy import JaxSerialEnergy, energy_of
from faran.models.serial.accelerated.frames import (
    Frame,
    MountFrames,
    RolloutValues,
    offset_by,
)
from faran.models.serial.accelerated.integration import (
    JaxSerialIntegrationScheme,
    Integration,
)
from faran.models.serial.accelerated.joints import JaxSerialLink
from faran.models.serial.accelerated.kinematics import mount_and_link_frames
from faran.models.serial.accelerated.momentum import JaxSerialMomentum, momentum_of
from faran.models.serial.accelerated.mount import (
    JaxSerialMotion,
    JaxSerialMovingMount,
)
from faran.models.serial.accelerated.split import JaxSerialSplit
from faran.models.serial.accelerated.pose import JaxSerialPoses, poses_of
from faran.models.serial.accelerated.velocity import (
    JaxSerialVelocities,
    velocities_of,
)
from faran.models.serial.accelerated.spatial import Wrench
from faran.models.serial.accelerated.states import (
    JaxSerialState,
    JaxSerialStateSequence,
    JaxSerialStateBatch,
    JaxSerialControlInputSequence,
)
from faran.models.serial.accelerated.tip import (
    JaxSerialWrenchSequence,
    JaxSerialTipWrench,
    JaxSerialProvidedTipWrench,
    JaxSerialReactionWrench,
)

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
    links: tuple[JaxSerialLink, ...]
    tip_wrench: JaxSerialTipWrench
    gravity: float
    integration_scheme: JaxSerialIntegrationScheme

    @staticmethod
    def create(
        *,
        mount: JaxSerialMount,
        links: Sequence[JaxSerialLink],
        tip_wrench: JaxSerialTipWrench,
        gravity: float,
        integration_scheme: JaxSerialIntegrationScheme,
    ) -> "JaxSerialModel":
        """Creates a serial chain model.

        Args:
            mount: What the first joint attaches the chain to.
            links: The links from the mount outward. The chain needs at least one link.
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

    def pose(
        self,
        states: JaxSerialStateBatch,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> JaxSerialPoses:
        """Returns the pose of a point on a link after each time step. Link 0 is the
        mount and link k is the k-th link from the mount. The point is given in the
        frame of the link, in m."""
        self._assert_is_link(link)
        self._assert_matches(states)

        return poses_of(
            states.positions_array,
            self._mount_frames(horizon=states.horizon).step_ends,
            chain=self._chain,
            link=link,
            point=point,
        )

    def velocity(
        self,
        states: JaxSerialStateBatch,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> JaxSerialVelocities:
        """Returns the velocity of a point on a link after each time step, in the world
        frame. Link 0 is the mount and link k is the k-th link from the mount. The
        point is given in the frame of the link, in m."""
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
        point: tuple[float, float] = (0.0, 0.0),
    ) -> JaxSerialMotion:
        """Returns the motion of a point on the mount or a link over the simulated
        inputs. Link 0 is the mount and link k is the k-th link from the mount. The
        point is given in the frame of the link, in m. The acceleration of each time
        step is the integration scheme's mean over the time step."""
        self._assert_is_link(link)

        return motion_of(
            self._integrate(inputs.array[..., None], initial_state),
            self._mount_frames(horizon=inputs.horizon).evaluations,
            chain=self._chain,
            integration_scheme=self.integration_scheme,
            link=link,
            point=tuple(point),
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
        assert 0 <= joint < len(self.links), (
            f"The joint must be one of the chain's joints. Expected 0 to "
            f"{len(self.links) - 1}, found {joint}."
        )

        return joint_wrench_sequence(
            self._integrate(inputs.array[..., None], initial_state),
            self._mount_frames(horizon=inputs.horizon).evaluations,
            self.tip_wrench.sequence(horizon=inputs.horizon),
            chain=self._chain,
            integration_scheme=self.integration_scheme,
            joint=joint,
        )

    def split(
        self,
        *,
        joints: Sequence[int],
        joint_wrenches: Sequence[SerialTipWrenchProvider[JaxSerialWrenchSequence]],
        mount_motions: Sequence[SerialMotionProvider[JaxSerialMotion]],
    ) -> JaxSerialSplit:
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

        return JaxSerialSplit(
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
    def _chain(self) -> JaxSerialChain:
        return JaxSerialChain(
            links=self.links, tip_point=self.tip_wrench.point, gravity=self.gravity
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
            self.tip_wrench.sequence(horizon=horizon),
            chain=chain,
            integration_scheme=self.integration_scheme,
        )

    def _mount_frames(self, *, horizon: int) -> MountFrames:
        return self.mount.mount_frames(
            horizon=horizon, integration_scheme=self.integration_scheme
        )

    def _mount_point_at(self, joint: int) -> PlanarPoint:
        origin = self.links[joint].joint.origin

        return PlanarPoint.of(x=origin.x, y=origin.y)

    def _part_mounts(
        self, mount_motions: Sequence[SerialMotionProvider[JaxSerialMotion]]
    ) -> tuple[JaxSerialMount, ...]:
        return (
            self.mount,
            *(JaxSerialMovingMount.create(motion=motion) for motion in mount_motions),
        )

    def _part_tip_wrenches(
        self,
        joint_wrenches: Sequence[SerialTipWrenchProvider[JaxSerialWrenchSequence]],
        mount_points: Sequence[PlanarPoint],
    ) -> tuple[JaxSerialTipWrench, ...]:
        return (
            *(
                JaxSerialProvidedTipWrench.create(
                    JaxSerialReactionWrench(wrench), point=point
                )
                for wrench, point in zip(joint_wrenches, mount_points)
            ),
            self.tip_wrench,
        )

    def _part_links(self, *, start: int, end: int) -> tuple[JaxSerialLink, ...]:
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

    def _assert_matches(self, states: JaxSerialStateBatch) -> None:
        assert states.coordinate_count == len(self.links), (
            f"The state batch must have one value per joint of the chain. Expected "
            f"{len(self.links)}, found {states.coordinate_count}."
        )


@jax.jit(static_argnames=("chain", "integration_scheme"))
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


@jax.jit(static_argnames=("chain", "integration_scheme", "link", "point"))
def motion_of(
    integration: Integration,
    mount: Frame,
    *,
    chain: JaxSerialChain,
    integration_scheme: JaxSerialIntegrationScheme,
    link: int,
    point: tuple[float, float],
) -> JaxSerialMotion:
    link_frame = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
    )[link]
    motion = offset_by(link_frame, offset=point)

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


@jax.jit(static_argnames=("chain", "integration_scheme", "joint"))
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
        positions=per_coordinate(integration.positions),
        velocities=per_coordinate(integration.velocities),
        accelerations=per_coordinate(integration.accelerations),
        tip=Wrench(*(element[:, None, None] for element in tips)),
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
    values: Float[JaxArray, " T D M"] | Float[JaxArray, " T S D M"],
) -> list[RolloutValues]:
    return list(jnp.moveaxis(values, -2, 0))
