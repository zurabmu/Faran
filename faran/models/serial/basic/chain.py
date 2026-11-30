from typing import Protocol
from dataclasses import dataclass

from faran.types import Array
from faran.models.serial.basic.frames import MountFrames
from faran.models.serial.basic.integration import NumPySerialIntegrationScheme
from faran.models.serial.basic.joints import NumPySerialLink
from faran.models.serial.common import SerialPoint

from jaxtyping import Float

import numpy as np


class NumPySerialMount(Protocol):
    def mount_frames(
        self, *, horizon: int, integration_scheme: NumPySerialIntegrationScheme
    ) -> MountFrames:
        """Returns the motion of the frame the first joint is mounted on, at the
        evaluations of the integration scheme."""
        ...


@dataclass(kw_only=True, frozen=True)
class NumPySerialChain:
    """The links of a serial chain under gravity.

    Attributes:
        tip_point: Where the tip wrench acts, as a position [x, y] relative to the last
            link.
    """

    links: tuple[NumPySerialLink, ...]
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
    inputs: Float[Array, "T D M"], *, chain: NumPySerialChain
) -> Float[Array, "T D M"]:
    lower, upper = np.array(chain.effort_limits).T

    return np.clip(inputs, lower[:, None], upper[:, None])
