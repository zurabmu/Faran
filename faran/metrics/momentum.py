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


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class MomentumMetricResult:
    """Linear momentum of the simulated system at each collected time step, in kg m/s.

    Attributes:
        x: Momentum along x at each time step.
        y: Momentum along y at each time step.
    """

    x: Float[Array, " T"]
    y: Float[Array, " T"]


@dataclass(kw_only=True, frozen=True)
class MomentumMetric[StateBatchT](Metric[MomentumMetricResult]):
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

    def compute(self, data: SimulationData) -> MomentumMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        momentum = self.model.momentum(states.batched())

        return MomentumMetricResult(
            x=momentum.x()[:, 0],
            y=momentum.y()[:, 0],
        )

    @property
    def name(self) -> str:
        return "momentum"
