from typing import Protocol, Self

from faran.types.collectors import SimulationData


class Measurements(Protocol):
    def append(self, later: Self) -> Self:
        """Returns these measurements followed by the measurements of later steps."""
        ...


class Metric[MeasurementsT: Measurements, ResultT](Protocol):
    def measure(self, data: SimulationData) -> MeasurementsT:
        """Measures each step of the data."""
        ...

    def result(self, measurements: MeasurementsT) -> ResultT:
        """Builds the result from the measurements of all steps so far."""
        ...

    @property
    def name(self) -> str:
        """The name of the metric."""
        ...
