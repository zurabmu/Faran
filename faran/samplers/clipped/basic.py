from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyControlInputBatchCreator,
    NumPyControlInputBatch,
    NumPySampler,
)

from jaxtyping import Float

import numpy as np


@dataclass(frozen=True)
class NumPyClippedSampler[InputSequenceT, BatchT: NumPyControlInputBatch](
    NumPySampler[InputSequenceT, BatchT]
):
    """Clips the samples of another sampler to the limits of each input, so that the
    samples, and every weighted average of them, stay within the limits."""

    inner: NumPySampler[InputSequenceT, BatchT]
    lower: Float[Array, " D_u"]
    upper: Float[Array, " D_u"]
    to_batch: NumPyControlInputBatchCreator[BatchT]

    @staticmethod
    def decorating[S, B: NumPyControlInputBatch](
        sampler: NumPySampler[S, B],
        *,
        limits: Sequence[tuple[float, float]],
        to_batch: NumPyControlInputBatchCreator[B],
    ) -> "NumPyClippedSampler[S, B]":
        """Creates a sampler that clips the samples of the given sampler.

        Args:
            sampler: The sampler whose samples are clipped.
            limits: The lower and the upper limit of each input, in the order of the
                inputs.
            to_batch: Wraps the clipped array in a control input batch.
        """
        lower, upper = np.asarray(limits, dtype=float).T

        return NumPyClippedSampler(
            inner=sampler, lower=lower, upper=upper, to_batch=to_batch
        )

    def sample(self, *, around: InputSequenceT) -> BatchT:
        samples = np.asarray(self.inner.sample(around=around))

        return self.to_batch(
            array=np.clip(samples, self.lower[None, :, None], self.upper[None, :, None])
        )

    @property
    def rollout_count(self) -> int:
        return self.inner.rollout_count
