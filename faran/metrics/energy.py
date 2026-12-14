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
from faran.metrics.measurements import GrowingArray

from jaxtyping import Float


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class EnergyMetricResult:
    """Energy of the simulated system at each collected time step, in joules.

    Attributes:
        kinetic: Kinetic energy at each time step.
        potential: Potential energy at each time step.
        total: Sum of the kinetic and potential energy at each time step.
    """

    kinetic: Float[Array, " T"]
    potential: Float[Array, " T"]
    total: Float[Array, " T"]


@dataclass(kw_only=True, frozen=True)
class EnergyMeasurements(Measurements):
    kinetic: GrowingArray
    potential: GrowingArray
    total: GrowingArray

    def append(self, later: "EnergyMeasurements") -> "EnergyMeasurements":
        return EnergyMeasurements(
            kinetic=self.kinetic.append(later.kinetic),
            potential=self.potential.append(later.potential),
            total=self.total.append(later.total),
        )


@dataclass(kw_only=True, frozen=True)
class EnergyMetric[StateBatchT](Metric[EnergyMeasurements, EnergyMetricResult]):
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

    def measure(self, data: SimulationData) -> EnergyMeasurements:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        energy = self.model.energy(states.batched())
        kinetic = energy.kinetic()[:, 0]
        potential = energy.potential()[:, 0]

        return EnergyMeasurements(
            kinetic=GrowingArray.of(kinetic),
            potential=GrowingArray.of(potential),
            total=GrowingArray.of(kinetic + potential),
        )

    def result(self, measurements: EnergyMeasurements) -> EnergyMetricResult:
        return EnergyMetricResult(
            kinetic=measurements.kinetic.array,
            potential=measurements.potential.array,
            total=measurements.total.array,
        )

    @property
    def name(self) -> str:
        return "energy"
