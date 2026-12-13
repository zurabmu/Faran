from typing import Self
from dataclasses import dataclass

from faran.types import Array, jaxtyped, NumPyObstacleSimulator, NumPyTime
from faran.obstacles.basic import NumPyPlanarObstaclePosesForTimeStep

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True)
class NumPyDynamicObstacleSimulator(
    NumPyObstacleSimulator[NumPyPlanarObstaclePosesForTimeStep]
):
    """The dynamic obstacle simulator moves each obstacle with a constant velocity at
    every step."""

    last: NumPyPlanarObstaclePosesForTimeStep
    velocities: Float[Array, "K 2"]

    time_step: float | None = None

    @staticmethod
    def create(
        *, positions: Float[Array, "K 2"], velocities: Float[Array, "K 2"]
    ) -> "NumPyDynamicObstacleSimulator":
        """Creates a simulator of obstacles that move with constant velocity. The heading
        of each obstacle points in the direction of the velocity of the obstacle.

        Args:
            positions: Initial position of each obstacle, in meters.
            velocities: Velocity of each obstacle, in m/s.
        """
        headings = headings_from(velocities)

        return NumPyDynamicObstacleSimulator(
            last=NumPyPlanarObstaclePosesForTimeStep.create(
                x=positions[:, 0], y=positions[:, 1], heading=headings
            ),
            velocities=velocities,
        )

    def with_time(self, time: NumPyTime) -> Self:
        return self.__class__(
            last=self.last, velocities=self.velocities, time_step=time.step_size
        )

    def step(self) -> NumPyPlanarObstaclePosesForTimeStep:
        assert self.time_step is not None, (
            "The time must be set with `with_time` to advance obstacle states."
        )

        x, y = step_obstacles(
            x=self.last.x(),
            y=self.last.y(),
            velocities=self.velocities,
            time_step=self.time_step,
        )

        self.last = NumPyPlanarObstaclePosesForTimeStep.create(
            x=x, y=y, heading=self.last.heading()
        )

        return self.last

    @property
    def obstacle_count(self) -> int:
        return self.last.count


def step_obstacles(
    *,
    x: Float[Array, " K"],
    y: Float[Array, " K"],
    velocities: Float[Array, "K 2"],
    time_step: float,
) -> tuple[Float[Array, " K"], Float[Array, " K"]]:
    new_x = x + velocities[:, 0] * time_step
    new_y = y + velocities[:, 1] * time_step

    return new_x, new_y


def headings_from(velocities: Float[Array, "K 2"]) -> Float[Array, " K"]:
    speed = np.linalg.norm(velocities, axis=1)
    heading = np.where(
        speed > 1e-6, np.arctan2(velocities[:, 1], velocities[:, 0]), 0.0
    )

    return heading
