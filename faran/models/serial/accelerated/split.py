from typing import TYPE_CHECKING
from dataclasses import dataclass

from faran.types import PlanarPoint
from faran.models.serial.accelerated.states import (
    JaxSerialState,
    JaxSerialControlInputSequence,
)

import jax.numpy as jnp

if TYPE_CHECKING:
    from faran.models.serial.accelerated.model import JaxSerialModel


@dataclass(kw_only=True, frozen=True)
class JaxSerialSplit:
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

    lower: "JaxSerialModel"
    upper: "JaxSerialModel"
    mount_point: PlanarPoint

    def lower_state(self, state: JaxSerialState) -> JaxSerialState:
        """Returns the state of the lower part in a state of the whole chain."""
        joint = len(self.lower.links)
        coordinate_count = state.coordinate_count

        return JaxSerialState(
            jnp.concatenate(
                [
                    state.array[:joint],
                    state.array[coordinate_count : coordinate_count + joint],
                ]
            )
        )

    def upper_state(self, state: JaxSerialState) -> JaxSerialState:
        """Returns the state of the upper part in a state of the whole chain."""
        joint = len(self.lower.links)
        coordinate_count = state.coordinate_count

        return JaxSerialState(
            jnp.concatenate(
                [
                    state.array[joint:coordinate_count],
                    state.array[coordinate_count + joint :],
                ]
            )
        )

    def inputs(
        self,
        *,
        lower: JaxSerialControlInputSequence,
        upper: JaxSerialControlInputSequence,
    ) -> JaxSerialControlInputSequence:
        """Returns the inputs of the whole chain, which apply the inputs of both
        parts."""
        return JaxSerialControlInputSequence(
            jnp.concatenate([lower.array, upper.array], axis=1)
        )
