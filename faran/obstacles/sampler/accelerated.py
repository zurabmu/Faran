from dataclasses import dataclass

from faran.types import JaxObstacleStateSampler, pytree
from faran.obstacles.accelerated import (
    JaxSampledPlanarObstaclePoses,
    JaxPlanarObstaclePoses,
)

from jaxtyping import PRNGKeyArray
from riskit import distribution

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class JaxGaussianPlanarObstaclePoseSampler(
    JaxObstacleStateSampler[JaxPlanarObstaclePoses, JaxSampledPlanarObstaclePoses]
):
    """Samples obstacle poses from a Gaussian distribution parameterized by predicted covariances."""

    key: pytree.Variable[PRNGKeyArray]

    @staticmethod
    def create(*, seed: int = 42) -> "JaxGaussianPlanarObstaclePoseSampler":
        """Creates a sampler that draws obstacle poses from the Gaussian distributions of
        the predicted obstacle states.

        Args:
            seed: Seed of the random number generator.
        """
        return JaxGaussianPlanarObstaclePoseSampler(
            key=pytree.variable(jax.random.key(seed))
        )

    def __call__(
        self, states: JaxPlanarObstaclePoses, *, count: int
    ) -> JaxSampledPlanarObstaclePoses:
        if states.count == 0:
            return states.single()

        if (covariance := states.covariance_array) is None:
            assert count == 1, (
                "It's pointless to take multiple samples, when covariance information is not available."
            )
            return states.single()

        T, D_O, _, K = covariance.shape

        mean = jnp.stack([states.x_array, states.y_array, states.heading_array], axis=1)
        flat_covariance = covariance.transpose(0, 3, 1, 2).reshape(-1, D_O, D_O)
        flat_mean = mean.transpose(0, 2, 1).reshape(-1, D_O)

        gaussian = distribution.jax.gaussian(
            mean=flat_mean, covariance=flat_covariance, key=self.key.get()
        )
        samples = gaussian.sample(count=count)
        self.key.set(gaussian.key)

        samples = samples.reshape(T, K, D_O, count).transpose(0, 2, 1, 3)

        return states.sampled(
            x=samples[:, 0, :, :], y=samples[:, 1, :, :], heading=samples[:, 2, :, :]
        )
