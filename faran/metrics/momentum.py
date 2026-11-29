from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    StateSequence,
    SimulationData,
    Metric,
    MomentumModel,
)
from faran.collectors import access

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class MomentumMetricResult:
    """Linear momentum of the simulated system at each collected time step, in kg m/s.

    Attributes:
        horizontal: Momentum along x at each time step.
        vertical: Momentum along y at each time step.
    """

    horizontal: Float[Array, " T"]
    vertical: Float[Array, " T"]


@dataclass(kw_only=True, frozen=True)
class MomentumMetric[StateBatchT](Metric[MomentumMetricResult]):
    """Metric reporting the linear momentum of the collected states, as the model
    measures it."""

    model: MomentumModel[StateBatchT]

    @staticmethod
    def create[S](*, model: MomentumModel[S]) -> "MomentumMetric[S]":
        """Creates a momentum metric.

        Args:
            model: Measures the linear momentum of a batch of the collected states.
        """
        return MomentumMetric(model=model)

    def compute(self, data: SimulationData) -> MomentumMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        momentum = self.model.momentum(states.batched())

        return MomentumMetricResult(
            horizontal=np.asarray(momentum.horizontal)[:, 0],
            vertical=np.asarray(momentum.vertical)[:, 0],
        )

    @property
    def name(self) -> str:
        return "momentum"
