from typing import NamedTuple, Protocol, Sequence
from dataclasses import dataclass

from faran.types import (
    PlanarPoint,
    SerialMountMotionProvider,
    SerialTipWrenchProvider,
)
from faran.models.serial.common import joint_ranges_of
from faran.models.serial.basic.joints import NumPySerialLink
from faran.models.serial.basic.mount import NumPySerialMotion
from faran.models.serial.basic.states import (
    NumPySerialState,
    NumPySerialControlInputSequence,
)
from faran.models.serial.basic.tip import NumPySerialWrenchSequence

import numpy as np


@dataclass(kw_only=True, frozen=True)
class NumPySerialSplitDescription:
    """Describes a split of a serial chain at a joint.

    Attributes:
        joint: The joint at which the chain is split, from 1 to the last joint.
        tip_wrench: Provides the tip wrench of the subchain that ends at the joint.
        mount_motion: Provides the motion of the mount of the subchain that starts at
            the joint. For joint k, the mount is link k of the chain.
        mount_point: The point on the mount at which `mount_motion` provides the
            motion of the mount. The point is given in the frame of the mount.
    """

    joint: int
    tip_wrench: SerialTipWrenchProvider[NumPySerialWrenchSequence]
    mount_motion: SerialMountMotionProvider[NumPySerialMotion]
    mount_point: PlanarPoint

    @staticmethod
    def create(
        *,
        joint: int,
        tip_wrench: SerialTipWrenchProvider[NumPySerialWrenchSequence],
        mount_motion: SerialMountMotionProvider[NumPySerialMotion],
        mount_point: PlanarPoint = PlanarPoint.origin(),
    ) -> "NumPySerialSplitDescription":
        return NumPySerialSplitDescription(
            joint=joint,
            tip_wrench=tip_wrench,
            mount_motion=mount_motion,
            mount_point=mount_point,
        )


class Subchain(Protocol):
    @property
    def links(self) -> tuple[NumPySerialLink, ...]:
        """The links of the subchain, in order from the mount of the subchain."""
        ...


@dataclass(kw_only=True, frozen=True)
class NumPySerialSplitter[SubchainT: Subchain]:
    """Holds the subchains of a split serial chain.

    Attributes:
        subchains: The subchains in order from the mount of the chain.
    """

    subchains: tuple[SubchainT, ...]

    def states(self, state: NumPySerialState) -> tuple[NumPySerialState, ...]:
        """Splits a state of the whole chain into the states of the subchains."""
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
    """Combines quantities of the subchains of a split serial chain into quantities of
    the whole chain."""

    subchain_count: int

    def inputs(
        self, subchains: Sequence[NumPySerialControlInputSequence]
    ) -> NumPySerialControlInputSequence:
        """Combines the inputs of the subchains into inputs of the whole chain. The
        inputs are given in the order of the subchains."""
        assert len(subchains) == self.subchain_count, (
            f"Each subchain needs inputs. Expected inputs for {self.subchain_count} "
            f"subchains, found inputs for {len(subchains)}."
        )

        return NumPySerialControlInputSequence.create(
            efforts=np.concatenate([inputs.efforts() for inputs in subchains], axis=1)
        )


class NumPySerialSplit[SubchainT: Subchain](NamedTuple):
    """A serial chain split into subchains."""

    splitter: NumPySerialSplitter[SubchainT]
    combiner: NumPySerialCombiner
