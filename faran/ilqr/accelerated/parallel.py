from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    JaxIlqrLineSearch,
    JaxIlqrSearchDirection,
    JaxIlqrStepSizeSelection,
)
from faran.ilqr.common import DEFAULT_STEP_SIZES, assert_valid_step_sizes

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp


@dataclass(frozen=True)
class JaxParallelLineSearch(JaxIlqrLineSearch):
    """Selects the step size whose trajectory has the lowest cost among a fixed set
    of step sizes. The selected step size is accepted when the cost of the trajectory
    is lower than the cost of the nominal states and inputs. A step size whose
    trajectory has a cost of NaN is never selected."""

    step_sizes: Float[JaxArray, " A"]

    @staticmethod
    def create(
        *, step_sizes: Sequence[float] = DEFAULT_STEP_SIZES
    ) -> "JaxParallelLineSearch":
        """Creates a line search that selects one of `step_sizes`.

        Args:
            step_sizes: The step sizes, which must be positive. By default, 11 step
                sizes from 1 to 0.001, spaced evenly on a log scale.
        """
        assert_valid_step_sizes(step_sizes)

        return JaxParallelLineSearch(jnp.asarray(step_sizes))

    def search(self, direction: JaxIlqrSearchDirection) -> JaxIlqrStepSizeSelection:
        reductions = direction.nominal_cost - direction.costs(self.step_sizes)
        index = jnp.argmax(jnp.where(jnp.isnan(reductions), -jnp.inf, reductions))

        return JaxIlqrStepSizeSelection(
            step_size=self.step_sizes[index], accepted=reductions[index] > 0.0
        )
