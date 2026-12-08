from typing import TYPE_CHECKING, NamedTuple, Sequence
from dataclasses import dataclass

from faran.types import SerialMotionProvider, SerialTipWrenchProvider
from faran.models.serial.common import joint_ranges_of
from faran.models.serial.accelerated.mount import JaxSerialMotion
from faran.models.serial.accelerated.states import (
    JaxSerialState,
    JaxSerialControlInputSequence,
)
from faran.models.serial.accelerated.tip import JaxSerialWrenchSequence

import jax.numpy as jnp

if TYPE_CHECKING:
    from faran.models.serial.accelerated.model import JaxSerialModel


@dataclass(kw_only=True, frozen=True)
class JaxSerialSplitDescription:
    """Describes where a serial chain is split, and what each of the two neighboring
    subchains receives at the split.

    Attributes:
        joint: The first joint of the subchain after the split. Joint 0 attaches the
            first link to the mount, so the joint is between 1 and the last joint.
        tip_wrench: Provides the tip wrench of the subchain before the joint, which
            acts on the last link of that subchain at the origin of the joint, with the
            moment about that point.
        mount_motion: Provides the motion of the mount of the subchain after the joint.
            The mount is at the origin of the joint and turns with the link before the
            joint, so the motion is what `motion(link=joint, point=point)` returns with
            the position of the origin of the joint as the point.
    """

    joint: int
    tip_wrench: SerialTipWrenchProvider[JaxSerialWrenchSequence]
    mount_motion: SerialMotionProvider[JaxSerialMotion]

    @staticmethod
    def create(
        *,
        joint: int,
        tip_wrench: SerialTipWrenchProvider[JaxSerialWrenchSequence],
        mount_motion: SerialMotionProvider[JaxSerialMotion],
    ) -> "JaxSerialSplitDescription":
        return JaxSerialSplitDescription(
            joint=joint, tip_wrench=tip_wrench, mount_motion=mount_motion
        )


@dataclass(kw_only=True, frozen=True)
class JaxSerialSplitter:
    """Holds the subchains of a split serial chain, which are simulated separately,
    and splits states of the whole chain into states of the subchains.

    Attributes:
        subchains: The subchains in order from the mount of the chain.
    """

    subchains: tuple["JaxSerialModel", ...]

    def states(self, state: JaxSerialState) -> tuple[JaxSerialState, ...]:
        """Returns the state of each subchain in a state of the whole chain."""
        return tuple(
            state_of_joints(state, start=start, end=end)
            for start, end in joint_ranges_of(
                len(subchain.links) for subchain in self.subchains
            )
        )


@dataclass(kw_only=True, frozen=True)
class JaxSerialCombiner:
    """Combines inputs of the subchains of a split serial chain into inputs of the
    whole chain."""

    subchain_count: int

    def inputs(
        self, subchains: Sequence[JaxSerialControlInputSequence]
    ) -> JaxSerialControlInputSequence:
        """Returns the inputs of the whole chain, which apply the inputs of each
        subchain, given in the order of the subchains."""
        assert len(subchains) == self.subchain_count, (
            f"Each subchain needs inputs. Expected inputs for {self.subchain_count} "
            f"subchains, found inputs for {len(subchains)}."
        )

        return JaxSerialControlInputSequence(
            jnp.concatenate([inputs.array for inputs in subchains], axis=1)
        )


class JaxSerialSplit(NamedTuple):
    """A serial chain split into subchains."""

    splitter: JaxSerialSplitter
    combiner: JaxSerialCombiner


def state_of_joints(state: JaxSerialState, *, start: int, end: int) -> JaxSerialState:
    first_velocity = state.coordinate_count

    return JaxSerialState(
        jnp.concatenate(
            [
                state.array[start:end],
                state.array[first_velocity + start : first_velocity + end],
            ]
        )
    )
