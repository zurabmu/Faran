from typing import TYPE_CHECKING, NamedTuple, Sequence
from dataclasses import dataclass

from faran.types import SerialMotionProvider, SerialTipWrenchProvider
from faran.models.serial.common import joint_ranges_of
from faran.models.serial.basic.mount import NumPySerialMotion
from faran.models.serial.basic.states import (
    NumPySerialState,
    NumPySerialControlInputSequence,
)
from faran.models.serial.basic.tip import NumPySerialWrenchSequence

import numpy as np

if TYPE_CHECKING:
    from faran.models.serial.basic.model import NumPySerialModel


@dataclass(kw_only=True, frozen=True)
class NumPySerialSplitDescription:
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
    tip_wrench: SerialTipWrenchProvider[NumPySerialWrenchSequence]
    mount_motion: SerialMotionProvider[NumPySerialMotion]

    @staticmethod
    def create(
        *,
        joint: int,
        tip_wrench: SerialTipWrenchProvider[NumPySerialWrenchSequence],
        mount_motion: SerialMotionProvider[NumPySerialMotion],
    ) -> "NumPySerialSplitDescription":
        return NumPySerialSplitDescription(
            joint=joint, tip_wrench=tip_wrench, mount_motion=mount_motion
        )


@dataclass(kw_only=True, frozen=True)
class NumPySerialSplitter:
    """Holds the subchains of a split serial chain, which are simulated separately,
    and splits states of the whole chain into states of the subchains.

    Attributes:
        subchains: The subchains in order from the mount of the chain.
    """

    subchains: tuple["NumPySerialModel", ...]

    def states(self, state: NumPySerialState) -> tuple[NumPySerialState, ...]:
        """Returns the state of each subchain in a state of the whole chain."""
        return tuple(
            NumPySerialState.create(
                positions=state.positions()[start:end],
                velocities=state.velocities()[start:end],
            )
            for start, end in joint_ranges_of(
                len(subchain.links) for subchain in self.subchains
            )
        )


@dataclass(kw_only=True, frozen=True)
class NumPySerialCombiner:
    """Combines inputs of the subchains of a split serial chain into inputs of the
    whole chain."""

    subchain_count: int

    def inputs(
        self, subchains: Sequence[NumPySerialControlInputSequence]
    ) -> NumPySerialControlInputSequence:
        """Returns the inputs of the whole chain, which apply the inputs of each
        subchain, given in the order of the subchains."""
        assert len(subchains) == self.subchain_count, (
            f"Each subchain needs inputs. Expected inputs for {self.subchain_count} "
            f"subchains, found inputs for {len(subchains)}."
        )

        return NumPySerialControlInputSequence.create(
            efforts=np.concatenate([inputs.efforts() for inputs in subchains], axis=1)
        )


class NumPySerialSplit(NamedTuple):
    """A serial chain split into subchains."""

    splitter: NumPySerialSplitter
    combiner: NumPySerialCombiner
