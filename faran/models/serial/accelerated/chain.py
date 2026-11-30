from typing import Protocol
from dataclasses import dataclass

from faran.models.serial.accelerated.frames import MountFrames
from faran.models.serial.accelerated.integration import JaxSerialIntegrationScheme
from faran.models.serial.accelerated.joints import JaxSerialLink
from faran.models.serial.common import SerialPoint

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


class JaxSerialMount(Protocol):
    def mount_frames(
        self, *, horizon: int, integration_scheme: JaxSerialIntegrationScheme
    ) -> MountFrames:
        """Returns the motion of the frame the first joint is mounted on, at the
        evaluations of the integration scheme."""
        ...


@dataclass(kw_only=True, frozen=True)
class JaxSerialChain:
    """The links of a serial chain under gravity.

    Attributes:
        tip_point: Where the tip wrench acts, as a position [x, y] relative to the last
            link.
    """

    links: tuple[JaxSerialLink, ...]
    tip_point: SerialPoint
    gravity: float

    @property
    def gravity_vector(self) -> tuple[float, float]:
        """The gravitational acceleration [x, y], in m/s²."""
        return (0.0, -self.gravity)

    @property
    def coordinate_count(self) -> int:
        return len(self.links)

    @property
    def effort_limits(self) -> list[tuple[float, float]]:
        return [link.joint.effort_limits for link in self.links]


def clipped(
    inputs: Float[JaxArray, "T D M"], *, chain: JaxSerialChain
) -> Float[JaxArray, "T D M"]:
    lower, upper = np.array(chain.effort_limits).T

    return jnp.clip(inputs, lower[:, None], upper[:, None])
