from typing import TYPE_CHECKING
from dataclasses import dataclass

from faran.types import PlanarPoint
from faran.models.serial.basic.states import (
    NumPySerialState,
    NumPySerialControlInputSequence,
)

import numpy as np

if TYPE_CHECKING:
    from faran.models.serial.basic.model import NumPySerialModel


@dataclass(kw_only=True, frozen=True)
class NumPySerialSplit:
    """A serial chain split at a joint into a lower and an upper part, which are
    simulated separately.

    Attributes:
        lower: The joints before the split joint, with the reaction to the joint wrench
            on the last link.
        upper: The split joint and the joints after it, on a mount that moves as the
            mount motion prescribes.
        mount_point: Where the mount of the upper part is, in the frame of the last
            link of the lower part, in m.
    """

    lower: "NumPySerialModel"
    upper: "NumPySerialModel"
    mount_point: PlanarPoint

    def lower_state(self, state: NumPySerialState) -> NumPySerialState:
        """Returns the state of the lower part in a state of the whole chain."""
        joint = len(self.lower.links)

        return NumPySerialState.create(
            positions=state.positions()[:joint], velocities=state.velocities()[:joint]
        )

    def upper_state(self, state: NumPySerialState) -> NumPySerialState:
        """Returns the state of the upper part in a state of the whole chain."""
        joint = len(self.lower.links)

        return NumPySerialState.create(
            positions=state.positions()[joint:], velocities=state.velocities()[joint:]
        )

    def inputs(
        self,
        *,
        lower: NumPySerialControlInputSequence,
        upper: NumPySerialControlInputSequence,
    ) -> NumPySerialControlInputSequence:
        """Returns the inputs of the whole chain, which apply the inputs of both
        parts."""
        return NumPySerialControlInputSequence.create(
            efforts=np.concatenate([lower.efforts(), upper.efforts()], axis=1)
        )
