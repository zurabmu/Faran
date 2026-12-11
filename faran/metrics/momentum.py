from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    StateSequence,
    SimulationData,
    Metric,
    Measurements,
    MomentumModel,
)
from faran.collectors import access

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class MomentumMetricResult(Measurements):
    """Linear momentum of the simulated system at each collected time step, in kg m/s.

    Attributes:
        x: Momentum along x at each time step.
        y: Momentum along y at each time step.
    """

    x: Float[Array, " T"]
    y: Float[Array, " T"]

    def append(self, later: "MomentumMetricResult") -> "MomentumMetricResult":
        return MomentumMetricResult(
            x=np.concatenate([self.x, later.x]), y=np.concatenate([self.y, later.y])
        )


@dataclass(kw_only=True, frozen=True)
class MomentumMetric[StateBatchT](Metric[MomentumMetricResult, MomentumMetricResult]):
    """The momentum metric reports the linear momentum of the collected states, as
    measured by the model that the metric is created with."""

    model: MomentumModel[StateBatchT]

    @staticmethod
    def create[S](*, model: MomentumModel[S]) -> "MomentumMetric[S]":
        """Creates a momentum metric.

        Args:
            model: Measures the linear momentum of a batch of the collected states.
        """
        return MomentumMetric(model=model)

    def measure(self, data: SimulationData) -> MomentumMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        momentum = self.model.momentum(states.batched())

        return MomentumMetricResult(
            x=momentum.x()[:, 0],
            y=momentum.y()[:, 0],
        )

    def result(self, measurements: MomentumMetricResult) -> MomentumMetricResult:
        return measurements

    @property
    def name(self) -> str:
        return "momentum"
