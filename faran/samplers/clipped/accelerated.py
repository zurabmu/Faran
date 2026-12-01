from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    JaxControlInputBatchCreator,
    JaxControlInputBatch,
    JaxSampler,
)

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class JaxClippedSampler[InputSequenceT, BatchT: JaxControlInputBatch](
    JaxSampler[InputSequenceT, BatchT]
):
    """Clips the samples of another sampler to the limits of each input, so that the
    samples, and every weighted average of them, stay within the limits."""

    inner: JaxSampler[InputSequenceT, BatchT]
    lower: Float[JaxArray, " D_u"]
    upper: Float[JaxArray, " D_u"]
    to_batch: JaxControlInputBatchCreator[BatchT]

    @staticmethod
    def decorating[S, B: JaxControlInputBatch](
        sampler: JaxSampler[S, B],
        *,
        limits: Sequence[tuple[float, float]],
        to_batch: JaxControlInputBatchCreator[B],
    ) -> "JaxClippedSampler[S, B]":
        """Creates a sampler that clips the samples of the given sampler.

        Args:
            sampler: The sampler whose samples are clipped.
            limits: The lower and the upper limit of each input, in the order of the
                inputs.
            to_batch: Wraps the clipped array in a control input batch.
        """
        lower, upper = jnp.asarray(limits, dtype=float).T

        return JaxClippedSampler(
            inner=sampler, lower=lower, upper=upper, to_batch=to_batch
        )

    def sample(self, *, around: InputSequenceT) -> BatchT:
        samples = self.inner.sample(around=around)

        return self.to_batch(
            array=clipped(samples.array, lower=self.lower, upper=self.upper)
        )

    @property
    def rollout_count(self) -> int:
        return self.inner.rollout_count


@jax.jit
@jaxtyped
def clipped(
    samples: Float[JaxArray, "T D_u M"],
    *,
    lower: Float[JaxArray, " D_u"],
    upper: Float[JaxArray, " D_u"],
) -> Float[JaxArray, "T D_u M"]:
    return jnp.clip(samples, lower[None, :, None], upper[None, :, None])
