from dataclasses import dataclass

from faran.types import SimulationData, Metric, Measurements


@dataclass(frozen=True)
class NamespacedMetric[MeasurementsT: Measurements, ResultT](
    Metric[MeasurementsT, ResultT]
):
    """A metric whose name is in a namespace."""

    namespace: str
    metric: Metric[MeasurementsT, ResultT]

    @staticmethod
    def create[M: Measurements, R](
        namespace: str, metric: Metric[M, R]
    ) -> "NamespacedMetric[M, R]":
        """Creates a metric that measures and builds results like `metric`, and is
        named `"<namespace>/<name of metric>"`. Metrics of the same kind can be in one
        registry when they are in different namespaces."""
        return NamespacedMetric(namespace=namespace, metric=metric)

    def measure(self, data: SimulationData) -> MeasurementsT:
        return self.metric.measure(data)

    def result(self, measurements: MeasurementsT) -> ResultT:
        return self.metric.result(measurements)

    @property
    def name(self) -> str:
        return f"{self.namespace}/{self.metric.name}"
