from typing import cast
from dataclasses import dataclass

from faran.types import NumPyObstacleStateSampler
from faran.obstacles.basic import (
    NumPySampledPlanarObstaclePoses,
    NumPyPlanarObstaclePoses,
)

from riskit import distribution

import numpy as np


type Rng = np.random.Generator


@dataclass(frozen=True)
class NumPyGaussianPlanarObstaclePoseSampler(
    NumPyObstacleStateSampler[NumPyPlanarObstaclePoses, NumPySampledPlanarObstaclePoses]
):
    """The Gaussian obstacle pose sampler draws obstacle poses from Gaussian
    distributions, with the predicted poses as the means and the predicted covariances
    as the covariances. Without predicted covariances, the sampler returns the predicted
    poses as the only sample."""

    rng: Rng

    @staticmethod
    def create(*, seed: int = 42) -> "NumPyGaussianPlanarObstaclePoseSampler":
        """Creates a sampler that draws obstacle poses from the Gaussian distributions of
        the predicted obstacle states.

        Args:
            seed: Seed of the random number generator.
        """
        return NumPyGaussianPlanarObstaclePoseSampler(rng=np.random.default_rng(seed))

    def __call__(
        self, states: NumPyPlanarObstaclePoses, *, count: int
    ) -> NumPySampledPlanarObstaclePoses:
        if states.count == 0:
            return cast(NumPySampledPlanarObstaclePoses, states.single())

        if (covariance := states.covariance()) is None:
            assert count == 1, (
                f"Obstacle states without a covariance allow only one sample, but {count} samples were requested."
            )
            return cast(NumPySampledPlanarObstaclePoses, states.single())

        T, D_O, _, K = covariance.shape

        mean = np.stack([states.x(), states.y(), states.heading()], axis=1)
        flat_covariance = covariance.transpose(0, 3, 1, 2).reshape(-1, D_O, D_O)
        flat_mean = mean.transpose(0, 2, 1).reshape(-1, D_O)

        samples = distribution.numpy.gaussian(
            mean=flat_mean, covariance=flat_covariance, rng=self.rng
        ).sample(count=count)

        samples = samples.reshape(T, K, D_O, count).transpose(0, 2, 1, 3)

        return states.sampled(
            x=samples[:, 0, :, :], y=samples[:, 1, :, :], heading=samples[:, 2, :, :]
        )
