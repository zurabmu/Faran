from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyIlqrLineSearch,
    NumPyIlqrSearchDirection,
    NumPyIlqrStepSizeSelection,
)
from faran.ilqr.common import DEFAULT_STEP_SIZES, assert_valid_step_sizes

from jaxtyping import Float

import numpy as np


@dataclass(frozen=True)
class NumPyParallelLineSearch(NumPyIlqrLineSearch):
    """Selects the step size whose trajectory has the lowest cost among a fixed set
    of step sizes. The selected step size is accepted when the cost of the trajectory
    is lower than the cost of the nominal states and inputs. A step size whose
    trajectory has a cost of NaN is never selected."""

    step_sizes: Float[Array, " A"]

    @staticmethod
    def create(
        *, step_sizes: Sequence[float] = DEFAULT_STEP_SIZES
    ) -> "NumPyParallelLineSearch":
        """Creates a line search that selects one of `step_sizes`.

        Args:
            step_sizes: The step sizes, which must be positive. By default, 11 step
                sizes from 1 to 0.001, spaced evenly on a log scale.
        """
        assert_valid_step_sizes(step_sizes)

        return NumPyParallelLineSearch(np.asarray(step_sizes, dtype=float))

    def search(self, direction: NumPyIlqrSearchDirection) -> NumPyIlqrStepSizeSelection:
        reductions = direction.nominal_cost - direction.costs(self.step_sizes)
        index = int(np.argmax(np.where(np.isnan(reductions), -np.inf, reductions)))

        return NumPyIlqrStepSizeSelection(
            step_size=float(self.step_sizes[index]),
            accepted=bool(reductions[index] > 0.0),
        )
