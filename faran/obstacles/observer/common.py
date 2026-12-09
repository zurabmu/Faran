from typing import Protocol
from dataclasses import dataclass

from faran.types import Array, ObstacleStatesForTimeStep, ObstacleStateObserver

from jaxtyping import Float

import numpy as np


class ObstacleStateCreator[ObstacleStatesForTimeStepT](Protocol):
    def __call__(self, array: Float[Array, "D_o K"], /) -> ObstacleStatesForTimeStepT:
        """Creates the obstacle states of one time step from an array of observed
        states."""
        ...


@dataclass(kw_only=True, frozen=True)
class NoisyObstacleStateObserver[ObstacleStatesForTimeStepT: ObstacleStatesForTimeStep]:
    """The noisy obstacle state observer adds zero-mean Gaussian noise to the observed
    obstacle states, and passes the noisy states to another observer."""

    inner: ObstacleStateObserver[ObstacleStatesForTimeStepT]
    to_states: ObstacleStateCreator[ObstacleStatesForTimeStepT]
    sigma: Float[Array, " D_o"]
    rng: np.random.Generator

    @staticmethod
    def decorate[OS: ObstacleStatesForTimeStep](
        observer: ObstacleStateObserver[OS],
        *,
        to_states: ObstacleStateCreator[OS],
        sigma: Float[Array, " D_o"],
        seed: int = 0,
    ) -> "NoisyObstacleStateObserver[OS]":
        """Creates an observer that adds zero-mean Gaussian noise to the observed states
        and passes the noisy states to `observer`.

        Args:
            observer: Observer that receives the noisy states.
            to_states: Creates the obstacle states that `observer` takes from an array of
                noisy states.
            sigma: Standard deviation of the noise for each dimension of the obstacle
                states.
            seed: Seed of the random number generator that draws the noise.
        """
        return NoisyObstacleStateObserver(
            inner=observer,
            to_states=to_states,
            sigma=sigma,
            rng=np.random.default_rng(seed),
        )

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        """Adds noise to `states` and passes the noisy states to the decorated observer."""
        self.inner.observe(
            self.to_states(
                (array := np.asarray(states))
                + self.rng.normal(0, self.sigma[:, np.newaxis], array.shape)
            )
        )
