from typing import Protocol
from dataclasses import dataclass

from faran.models.serial.chain.common import SerialLink
from faran.models.serial.kinematics.common import MountFrames
from faran.models.serial.integration import JaxSerialIntegrationScheme

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np

type Values = JaxArray | float
"""A JAX array of per-rollout values, or a scalar."""


class JaxSerialMount(Protocol):
    def mount_frames(
        self, *, horizon: int, integration_scheme: JaxSerialIntegrationScheme
    ) -> MountFrames:
        """Returns the motion of the frame the first joint is mounted on, at the
        evaluations of the integration scheme."""
        ...


@dataclass(kw_only=True, frozen=True)
class JaxSerialChain:
    """The static description of a chain that compiled functions take."""

    links: tuple[SerialLink, ...]
    tip_point: tuple[float, float]
    """Where the tip wrench acts, as a position [x, y] relative to the last link."""

    gravity: float

    @property
    def coordinate_count(self) -> int:
        return len(self.links)

    @property
    def effort_limits(self) -> list[tuple[float, float]]:
        return [link.effort_limits for link in self.links]


def clipped(
    inputs: Float[JaxArray, "T D M"], *, chain: JaxSerialChain
) -> Float[JaxArray, "T D M"]:
    lower, upper = np.array(chain.effort_limits).T

    return jnp.clip(inputs, lower[:, None], upper[:, None])
