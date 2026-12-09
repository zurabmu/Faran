from typing import Protocol

from faran.types.collectors import SimulationData


class Metric[ResultT](Protocol):
    def compute(self, data: SimulationData) -> ResultT:
        """Computes the metric from the simulation data."""
        ...

    @property
    def name(self) -> str:
        """The name of the metric."""
        ...
