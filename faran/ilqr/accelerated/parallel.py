from typing import Final, Sequence
from dataclasses import dataclass

from faran.types import IlqrLineSearch, IlqrStepSizeSelection

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np

DEFAULT_STEP_SIZES: Final = tuple(np.logspace(0.0, -3.0, 11).tolist())


@dataclass(frozen=True)
class JaxParallelLineSearch(IlqrLineSearch):
    """Selects the step size whose rollout has the lowest cost among a fixed set of
    step sizes. The selected step size is accepted when the cost of the rollout is
    lower than the cost of the nominal states and inputs. A step size whose rollout has
    a cost of NaN is never selected."""

    _step_sizes: Float[JaxArray, " A"]

    @staticmethod
    def create(
        *, step_sizes: Sequence[float] = DEFAULT_STEP_SIZES
    ) -> "JaxParallelLineSearch":
        """Creates a line search that selects one of `step_sizes`.

        Args:
            step_sizes: The step sizes, which must be positive. By default, 11 step
                sizes from 1 to 0.001, spaced evenly on a log scale.
        """
        sizes = np.asarray(step_sizes)

        assert sizes.size > 0, (
            "The line search needs at least one step size, found none."
        )
        assert np.all(sizes > 0.0), f"The step sizes must be positive, found {sizes}."

        return JaxParallelLineSearch(jnp.asarray(sizes))

    @property
    def step_sizes(self) -> Float[JaxArray, " A"]:
        return self._step_sizes

    def select(
        self,
        *,
        actual_reductions: Float[JaxArray, " A"],
        expected_reductions: Float[JaxArray, " A"],
    ) -> IlqrStepSizeSelection:
        index = jnp.argmax(
            jnp.where(jnp.isnan(actual_reductions), -jnp.inf, actual_reductions)
        )

        return IlqrStepSizeSelection(
            index=index,
            accepted=reduction_ratio(
                actual=actual_reductions[index], expected=expected_reductions[index]
            )
            > 0.0,
        )


def reduction_ratio(
    *, actual: Float[JaxArray, ""], expected: Float[JaxArray, ""]
) -> Float[JaxArray, ""]:
    # NOTE: A step size that is expected to reduce nothing is judged by the sign of the
    # actual reduction alone.
    return jnp.where(expected > 0.0, actual / expected, jnp.sign(actual))
