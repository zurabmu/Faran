from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    StateSequence,
    SimulationData,
    Metric,
    Measurements,
    EnergyModel,
)
from faran.collectors import access

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class EnergyMetricResult(Measurements):
    """Energy of the simulated system at each collected time step, in joules.

    Attributes:
        kinetic: Kinetic energy at each time step.
        potential: Potential energy at each time step.
        total: Sum of the kinetic and potential energy at each time step.
    """

    kinetic: Float[Array, " T"]
    potential: Float[Array, " T"]
    total: Float[Array, " T"]

    def append(self, later: "EnergyMetricResult") -> "EnergyMetricResult":
        return EnergyMetricResult(
            kinetic=np.concatenate([self.kinetic, later.kinetic]),
            potential=np.concatenate([self.potential, later.potential]),
            total=np.concatenate([self.total, later.total]),
        )


@dataclass(kw_only=True, frozen=True)
class EnergyMetric[StateBatchT](Metric[EnergyMetricResult, EnergyMetricResult]):
    """The energy metric reports the energy of the collected states, as measured by
    the model that the metric is created with."""

    model: EnergyModel[StateBatchT]

    @staticmethod
    def create[S](*, model: EnergyModel[S]) -> "EnergyMetric[S]":
        """Creates an energy metric.

        Args:
            model: Measures the energy of a batch of the collected states.
        """
        return EnergyMetric(model=model)

    def measure(self, data: SimulationData) -> EnergyMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        energy = self.model.energy(states.batched())
        kinetic = energy.kinetic()[:, 0]
        potential = energy.potential()[:, 0]

        return EnergyMetricResult(
            kinetic=kinetic, potential=potential, total=kinetic + potential
        )

    def result(self, measurements: EnergyMetricResult) -> EnergyMetricResult:
        return measurements

    @property
    def name(self) -> str:
        return "energy"
