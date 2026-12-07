from typing import TYPE_CHECKING, Sequence
from dataclasses import dataclass

from faran.types import PlanarPoint
from faran.models.serial.common import joint_ranges_of
from faran.models.serial.accelerated.states import (
    JaxSerialState,
    JaxSerialControlInputSequence,
)

import jax.numpy as jnp

if TYPE_CHECKING:
    from faran.models.serial.accelerated.model import JaxSerialModel


@dataclass(kw_only=True, frozen=True)
class JaxSerialSplit:
    """A serial chain split at joints into parts, which are simulated separately.

    Attributes:
        parts: The parts in order from the mount of the chain. Each part after the
            first is on a mount that moves as the mount motion of the part prescribes.
            Each part before the last receives the reaction to the joint wrench on the
            last link of the part.
        mount_points: Where the mount of each part after the first is, in the frame of
            the last link of the previous part, in m.
    """

    parts: tuple["JaxSerialModel", ...]
    mount_points: tuple[PlanarPoint, ...]

    def states(self, state: JaxSerialState) -> tuple[JaxSerialState, ...]:
        """Returns the state of each part in a state of the whole chain."""
        coordinate_count = state.coordinate_count

        return tuple(
            JaxSerialState(
                jnp.concatenate(
                    [
                        state.array[start:end],
                        state.array[coordinate_count + start : coordinate_count + end],
                    ]
                )
            )
            for start, end in joint_ranges_of(len(part.links) for part in self.parts)
        )

    def inputs(
        self, *, parts: Sequence[JaxSerialControlInputSequence]
    ) -> JaxSerialControlInputSequence:
        """Returns the inputs of the whole chain, which apply the inputs of each part.
        The inputs of the parts are given in the order of the parts."""
        assert len(parts) == len(self.parts), (
            f"Each part needs inputs. Expected inputs for {len(self.parts)} parts, "
            f"found inputs for {len(parts)}."
        )

        return JaxSerialControlInputSequence(
            jnp.concatenate([inputs.array for inputs in parts], axis=1)
        )
