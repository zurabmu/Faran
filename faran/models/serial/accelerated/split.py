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
    """Describes a split of a serial chain at a joint.

    Attributes:
        joint: The joint at which the chain is split, from 1 to the last joint.
        tip_wrench: Provides the tip wrench of the subchain that ends at the joint.
        mount_motion: Provides the motion of the mount of the subchain that starts at
            the joint. For joint k, the mount is link k of the chain.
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
    """Holds the subchains of a split serial chain.

    Attributes:
        subchains: The subchains in order from the mount of the chain.
    """

    subchains: tuple["JaxSerialModel", ...]

    def states(self, state: JaxSerialState) -> tuple[JaxSerialState, ...]:
        """Splits a state of the whole chain into the states of the subchains."""
        return tuple(
            state_of_joints(state, start=start, end=end)
            for start, end in joint_ranges_of(
                len(subchain.links) for subchain in self.subchains
            )
        )


@dataclass(kw_only=True, frozen=True)
class JaxSerialCombiner:
    """Combines quantities of the subchains of a split serial chain into quantities of
    the whole chain."""

    subchain_count: int

    def inputs(
        self, subchains: Sequence[JaxSerialControlInputSequence]
    ) -> JaxSerialControlInputSequence:
        """Combines the inputs of the subchains into inputs of the whole chain. The
        inputs are given in the order of the subchains."""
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
