from typing import Final, cast
from dataclasses import dataclass
from functools import lru_cache

from faran.types import (
    Array,
    NumPyControlInputBatchCreator,
    NumPyControlInputSequence,
    NumPyControlInputBatch,
    NumPySampler,
)
from faran.samplers.basic import StandardDeviationDescription, standardize

from jaxtyping import Float

from scipy.stats.qmc import Halton
from scipy.stats import norm
from scipy.interpolate import CubicSpline

import numpy as np


@dataclass(kw_only=True)
class NumPyHaltonSplineSampler[
    BatchT: NumPyControlInputBatch,
](NumPySampler[NumPyControlInputSequence, BatchT]):
    """Perturbs a nominal control sequence with noise that is drawn from a Halton sequence
    at the knots of a cubic spline and interpolated between the knots.
    """

    standard_deviation: Final[Float[Array, " D_u"]]
    to_batch: Final[NumPyControlInputBatchCreator[BatchT]]
    knot_count: Final[int]
    seed: Final[int]
    halton_start_index: int

    _rollout_count: Final[int]

    @staticmethod
    def create[B: NumPyControlInputBatch](
        *,
        standard_deviation: StandardDeviationDescription,
        rollout_count: int,
        knot_count: int,
        to_batch: NumPyControlInputBatchCreator[B],
        seed: int,
    ) -> "NumPyHaltonSplineSampler[B]":
        """Creates a sampler that adds noise to a nominal control input sequence, where the
        noise changes smoothly over time.

        Args:
            standard_deviation: The standard deviation of the noise in each dimension of
                the control inputs.
            rollout_count: The number of rollouts M.
            to_batch: Wraps the sampled array in a control input batch.
            knot_count: The number of knots of the spline over the horizon. The number
                must be at least 2 and at most the length of the horizon.
            seed: The seed with which the Halton sequence is scrambled.
        """
        return NumPyHaltonSplineSampler(
            standard_deviation=standardize.std(standard_deviation),
            to_batch=to_batch,
            knot_count=knot_count,
            seed=seed,
            halton_start_index=0,
            _rollout_count=rollout_count,
        )

    def __post_init__(self) -> None:
        assert self.knot_count >= 2, "Knot count must be at least 2."

    def sample(self, *, around: NumPyControlInputSequence) -> BatchT:
        assert self.knot_count <= around.horizon, (
            f"Knot count ({self.knot_count}) cannot exceed time horizon ({around.horizon})."
        )

        halton_samples = self._generate_halton_samples()
        gaussian_knots = self._transform_to_gaussian(halton_samples)
        perturbations = self._interpolate_knots(
            gaussian_knots=gaussian_knots, time_horizon=around.horizon
        )

        scaled_perturbations = perturbations * self.standard_deviation[None, :, None]
        samples = around.array[..., None] + scaled_perturbations

        return self.to_batch(array=samples)

    @property
    def dimension(self) -> int:
        return self.standard_deviation.shape[0]

    @property
    def rollout_count(self) -> int:
        return self._rollout_count

    def _generate_halton_samples(self) -> Float[Array, "M N_knot"]:
        halton_dimensions = self.knot_count * self.dimension
        halton_sequence = Halton(d=halton_dimensions, scramble=True, seed=self.seed)  # type: ignore
        halton_sequence.fast_forward(self.halton_start_index)

        uniform_samples = halton_sequence.random(n=self.rollout_count)
        self.halton_start_index += self.rollout_count

        return uniform_samples

    def _transform_to_gaussian(
        self, halton_samples: Float[Array, "M N_knot"]
    ) -> Float[Array, "M N_knot D_u"]:
        rollout_count = halton_samples.shape[0]

        # NOTE: The samples are clipped because `norm.ppf` is infinite at 0 and 1.
        clipped = np.clip(halton_samples, 1e-10, 1 - 1e-10)
        gaussian_samples = norm.ppf(clipped)

        return cast(
            Float[Array, "M N_knot D_u"],
            gaussian_samples.reshape(rollout_count, self.knot_count, self.dimension),
        )

    def _interpolate_knots(
        self, *, gaussian_knots: Float[Array, "M N_knot D_u"], time_horizon: int
    ) -> Float[Array, "T D_u M"]:
        knot_times = knot_times_for(
            time_horizon=time_horizon, knot_count=self.knot_count
        )

        evaluation_times = np.arange(time_horizon)
        knots_batched = gaussian_knots.transpose(1, 0, 2).reshape(self.knot_count, -1)
        spline = CubicSpline(knot_times, knots_batched)

        perturbations_flat = spline(evaluation_times)
        perturbations = perturbations_flat.reshape(
            time_horizon, self.rollout_count, self.dimension
        )

        return perturbations.transpose(0, 2, 1)


@lru_cache
def knot_times_for(*, time_horizon: int, knot_count: int) -> Float[Array, " N_knot"]:
    return np.linspace(0, time_horizon - 1, knot_count)
