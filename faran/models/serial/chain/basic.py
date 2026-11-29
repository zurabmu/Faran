from typing import Protocol, Sequence
from dataclasses import dataclass

from faran.types import Array
from faran.models.serial.chain.common import SerialLink
from faran.models.serial.kinematics.common import MountFrames
from faran.models.serial.integration import NumPySerialIntegrationScheme

from jaxtyping import Float

import numpy as np

type Values = Array | float
"""A NumPy array of per-rollout values, or a scalar."""


class NumPySerialMount(Protocol):
    def mount_frames(
        self, *, horizon: int, integration_scheme: NumPySerialIntegrationScheme
    ) -> MountFrames:
        """Returns the motion of the frame the first joint is mounted on, at the
        evaluations of the integration scheme."""
        ...


@dataclass(kw_only=True, frozen=True)
class NumPySerialChain:
    mount: NumPySerialMount
    links: Sequence[SerialLink]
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
    inputs: Float[Array, "T D M"], *, chain: NumPySerialChain
) -> Float[Array, "T D M"]:
    lower, upper = np.array(chain.effort_limits).T

    return np.clip(inputs, lower[:, None], upper[:, None])
