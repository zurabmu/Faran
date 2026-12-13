from typing import Self
from dataclasses import dataclass

from faran.types import jaxtyped, JaxObstacleSimulator, JaxTime
from faran.obstacles.accelerated import JaxPlanarObstaclePosesForTimeStep

from jaxtyping import Array as JaxArray, Float, Scalar

import jax
import jax.numpy as jnp


@dataclass(kw_only=True)
class JaxDynamicObstacleSimulator(
    JaxObstacleSimulator[JaxPlanarObstaclePosesForTimeStep]
):
    """The dynamic obstacle simulator moves each obstacle with a constant velocity at
    every step."""

    last: JaxPlanarObstaclePosesForTimeStep
    velocities: Float[JaxArray, "K 2"]

    time_step: Scalar | None = None

    @staticmethod
    def create(
        *, positions: Float[JaxArray, "K 2"], velocities: Float[JaxArray, "K 2"]
    ) -> "JaxDynamicObstacleSimulator":
        """Creates a simulator of obstacles that move with constant velocity. The heading
        of each obstacle points in the direction of the velocity of the obstacle.

        Args:
            positions: Initial position of each obstacle, in meters.
            velocities: Velocity of each obstacle, in m/s.
        """
        headings = headings_from(velocities)

        return JaxDynamicObstacleSimulator(
            last=JaxPlanarObstaclePosesForTimeStep.create(
                x=positions[:, 0], y=positions[:, 1], heading=headings
            ),
            velocities=velocities,
        )

    def with_time(self, time: JaxTime) -> Self:
        return self.__class__(
            last=self.last,
            velocities=self.velocities,
            time_step=time.step_size_scalar,
        )

    def step(self) -> JaxPlanarObstaclePosesForTimeStep:
        assert self.time_step is not None, (
            "The time must be set with `with_time` to advance obstacle states."
        )

        x, y = step_obstacles(
            x=self.last.x_array,
            y=self.last.y_array,
            velocities=self.velocities,
            time_step=self.time_step,
        )

        self.last = JaxPlanarObstaclePosesForTimeStep.create(
            x=x, y=y, heading=self.last.heading_array
        )

        return self.last

    @property
    def obstacle_count(self) -> int:
        return self.last.count


@jax.jit
@jaxtyped
def step_obstacles(
    *,
    x: Float[JaxArray, " K"],
    y: Float[JaxArray, " K"],
    velocities: Float[JaxArray, "K 2"],
    time_step: Scalar,
) -> tuple[Float[JaxArray, " K"], Float[JaxArray, " K"]]:
    new_x = x + velocities[:, 0] * time_step
    new_y = y + velocities[:, 1] * time_step
    return new_x, new_y


@jax.jit
@jaxtyped
def headings_from(velocities: Float[JaxArray, "K 2"]) -> Float[JaxArray, " K"]:
    speed = jnp.linalg.norm(velocities, axis=1)
    return jnp.where(speed > 1e-6, jnp.arctan2(velocities[:, 1], velocities[:, 0]), 0.0)
