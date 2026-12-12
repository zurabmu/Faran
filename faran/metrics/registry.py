from typing import Mapping, Sequence, Any, overload
from dataclasses import dataclass
from collections import Counter

from faran.types import (
    SimulationData,
    SimulationDataAccessor,
    Required,
    NotRequired,
    Metric,
    Measurements,
)

from faran.collectors import CollectorRegistry


class DuplicateMetricNameError(Exception):
    """Raised when a metric registry is created with several metrics of the same
    name."""


@dataclass(frozen=True)
class Measured[MeasurementsT: Measurements]:
    measurements: MeasurementsT
    step_count: int

    def append(
        self, measurements: MeasurementsT, *, step_count: int
    ) -> "Measured[MeasurementsT]":
        return Measured(
            measurements=self.measurements.append(measurements),
            step_count=self.step_count + step_count,
        )


@dataclass
class MetricRegistry:
    """The metric registry computes the results of metrics from the collected data."""

    metrics_by_name: Mapping[str, Metric]
    measured_by_name: dict[str, Measured]
    collectors: CollectorRegistry

    @staticmethod
    def of(*metrics: Metric, collectors: CollectorRegistry) -> "MetricRegistry":
        """Creates a registry that computes `metrics` from the data of `collectors`.

        Raises:
            DuplicateMetricNameError: When several metrics have the same name.
        """
        check_that_names_are_unique(metrics)

        return MetricRegistry(
            metrics_by_name={metric.name: metric for metric in metrics},
            measured_by_name={},
            collectors=collectors,
        )

    @overload
    def get[R](self, metric: Metric[Any, R]) -> R: ...

    @overload
    def get(self, metric: str) -> Any: ...

    def get[R](self, metric: Metric[Any, R] | str) -> R | Any:
        """Returns the result of `metric`, which is a metric of the registry or the name
        of a metric of the registry.

        The first call for a metric measures the steps from step 0 on, and each later
        call measures only the steps collected since the previous call. The result is
        built from the measurements of all steps so far.

        Raises:
            DiscardedStepsError: When a collector discarded a step before the step was
                measured.
        """
        found_metric = self._metric_named(
            metric if isinstance(metric, str) else metric.name
        )
        measured = self._measured(found_metric)
        self.measured_by_name[found_metric.name] = measured

        return found_metric.result(measured.measurements)

    @overload
    def data[T](self, accessor: SimulationDataAccessor[T, Required], /) -> T:
        """Returns the data of `accessor` from `data()`. The data must be present."""
        ...

    @overload
    def data[T](self, accessor: SimulationDataAccessor[T, NotRequired], /) -> T | None:
        """Returns the data of `accessor` from `data()`, or `None` when the data is
        missing."""
        ...

    @overload
    def data(self) -> SimulationData:
        """Returns the data collected by the collectors of the registry, as
        `CollectorRegistry.data()` does."""
        ...

    @overload
    def data(self, *, start_step: int) -> SimulationData:
        """Returns the data collected by the collectors of the registry from
        `start_step` on, as `CollectorRegistry.data(start_step=...)` does."""
        ...

    def data(
        self,
        accessor: SimulationDataAccessor | None = None,
        *,
        start_step: int | None = None,
    ) -> Any:
        data = (
            self.collectors.data()
            if start_step is None
            else self.collectors.data(start_step=start_step)
        )

        return data if accessor is None else data(accessor)

    def _metric_named(self, name: str) -> Metric:
        found_metric = self.metrics_by_name.get(name)

        assert found_metric is not None, (
            f"Metric with name '{name}' not found in registry."
        )

        return found_metric

    def _measured(self, metric: Metric) -> Measured:
        measured = self.measured_by_name.get(metric.name)

        if measured is None:
            return self._measured_from_start(metric)

        if (new_step_count := self.collectors.count - measured.step_count) == 0:
            return measured

        return measured.append(
            metric.measure(self.collectors.data(start_step=measured.step_count)),
            step_count=new_step_count,
        )

    def _measured_from_start(self, metric: Metric) -> Measured:
        step_count = self.collectors.count

        assert step_count > 0, (
            f"Expected a collected step to measure the metric '{metric.name}', but no "
            "step was collected."
        )

        return Measured(
            measurements=metric.measure(self.collectors.data(start_step=0)),
            step_count=step_count,
        )


def check_that_names_are_unique(metrics: Sequence[Metric]) -> None:
    counts = Counter(metric.name for metric in metrics)

    if duplicates := [name for name, count in counts.items() if count > 1]:
        raise DuplicateMetricNameError(
            "Expected the metrics of a registry to have different names, but several "
            f"metrics are named {', '.join(repr(name) for name in duplicates)}. "
            "Metrics of the same kind can be put in different namespaces with "
            "`metrics.namespaced`."
        )
