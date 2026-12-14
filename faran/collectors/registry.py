from warnings import warn
from typing import Protocol, Sequence, Any, Callable, overload
from dataclasses import dataclass

from faran.types import (
    SimulationData,
    SimulationDataAccessor,
    Required,
    NotRequired,
)
from faran.collectors.retention import Retention

import numpy as np


type OnModifyCallback = Callable[[], None]
type OnDiscardCallback = Callable[[], None]


class NoCollectedDataWarning(RuntimeWarning):
    """Warning issued when a collector of a registry has collected no data."""


class DiscardedStepsError(Exception):
    """Raised when the data of a step is requested after a collector discarded the
    step."""


class DataTransformer[InputT, OutputT = Any](Protocol):
    def __call__(self, data: Sequence[InputT], /) -> OutputT:
        """Converts the collected items into the value that the simulation data maps
        the key of the collector to."""
        ...


class Collector[T](Protocol):
    """A collector collects data during a simulation, and calls the registered
    callbacks whenever new data is collected."""

    def on_modified(self, callback: OnModifyCallback) -> None:
        """Registers `callback`, which is called whenever new data is collected."""
        ...

    def on_discarding(self, callback: OnDiscardCallback) -> None:
        """Registers `callback`, which is called before the collector discards the
        items of steps."""
        ...

    def items(self, *, steps: range) -> Sequence[T]:
        """Returns the items of `steps`, which must be steps that the collector retains."""
        ...

    def head(self, *, steps: int) -> Sequence[T]:
        """Returns the items of the first `steps` retained steps."""
        ...

    def tail(self, *, steps: int) -> Sequence[T]:
        """Returns the items of the last `steps` retained steps."""
        ...

    def latest(self) -> T:
        """Returns the item of the last step."""
        ...

    @property
    def retained_steps(self) -> range:
        """Steps whose items the collector retains."""
        ...

    @property
    def retention(self) -> Retention:
        """Determines which steps the collector retains."""
        ...

    @property
    def count(self) -> int:
        """Number of collected steps, discarded steps included."""
        ...

    @property
    def key(self) -> str:
        """Key that the simulation data maps to the collected data."""
        ...

    @property
    def transformer(self) -> DataTransformer[T, Any]:
        """Transformer that converts the collected items into the value that the
        simulation data stores."""
        ...


class HasCallbacks(Protocol):
    @property
    def _callbacks(self) -> list[OnModifyCallback]:
        """Callbacks registered with `on_modified`."""
        ...


class IdentityTransformer[InputT]:
    def __call__(self, data: Sequence[InputT], /) -> Sequence[InputT]:
        return data


class ModificationNotifierMixin:
    def notify(self: HasCallbacks) -> None:
        for callback in self._callbacks:
            callback()

    def on_modified(self: HasCallbacks, callback: OnModifyCallback) -> None:
        self._callbacks.append(callback)


@dataclass
class CollectorRegistry:
    """The collector registry combines the data of several collectors into one set of
    simulation data."""

    collectors: tuple[Collector, ...]
    _data: SimulationData | None

    @staticmethod
    def of(*args: Collector) -> "CollectorRegistry":
        """Creates a registry of the given collectors, which must have the same
        retention."""
        registry = CollectorRegistry(collectors=(), _data=None)
        registry.collectors = tuple(
            registry._with_callback(collector)
            for collector in args
            if collector is not None
        )
        assert_same_retention(registry.collectors)

        return registry

    def on_modified(self, callback: OnModifyCallback) -> None:
        """Registers a callback that runs whenever any of the collectors collects new data."""
        for collector in self.collectors:
            collector.on_modified(callback)

    def on_discarding(self, callback: OnDiscardCallback) -> None:
        """Registers a callback that runs before any of the collectors discards the
        items of steps."""
        for collector in self.collectors:
            collector.on_discarding(callback)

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
        """Returns the data of the steps that every collector retained.

        Warns:
            NoCollectedDataWarning: For each collector that has not collected any data.
        """
        ...

    @overload
    def data(self, *, start_step: int) -> SimulationData:
        """Returns the data of the steps from `start_step` on.

        Raises:
            DiscardedStepsError: When a collector already discarded `start_step`.

        Warns:
            NoCollectedDataWarning: For each collector that has not collected any data.
        """
        ...

    def data(
        self,
        accessor: SimulationDataAccessor | None = None,
        *,
        start_step: int | None = None,
    ) -> Any:
        data = (
            self._retained_data()
            if start_step is None
            else self._data_from(start_step=start_step)
        )

        return data if accessor is None else data(accessor)

    @property
    def count(self) -> int:
        """Number of steps that every collector with data collected, discarded steps
        included."""
        return min(
            (collector.count for collector in self._collectors_with_data()), default=0
        )

    def _modified(self) -> None:
        self._data = None

    def _retained_data(self) -> SimulationData:
        if self._data is None:
            self._data = self._collect_data(
                steps=steps_retained_by_all(self._collectors_with_data())
            )

        return self._data

    def _data_from(self, *, start_step: int) -> SimulationData:
        collectors = self._collectors_with_data()
        check_that_step_is_retained(start_step, by=collectors)

        return self._collect_data(
            steps=range(start_step, steps_retained_by_all(collectors).stop)
        )

    def _collect_data(self, *, steps: range) -> SimulationData:
        for collector in self.collectors:
            if collector.count == 0:
                warn(
                    f"Collector for key '{collector.key}' has not collected any data.",
                    NoCollectedDataWarning,
                )

        return SimulationData.create(
            {
                collector.key: collector.transformer(collector.items(steps=steps))
                for collector in self._collectors_with_data()
            },
            steps=np.arange(steps.start, steps.stop),
        )

    def _collectors_with_data(self) -> list[Collector]:
        return [collector for collector in self.collectors if collector.count > 0]

    def _with_callback(self, collector: Collector) -> Collector:
        collector.on_modified(self._modified)
        return collector


def assert_same_retention(collectors: Sequence[Collector]) -> None:
    retentions = [collector.retention for collector in collectors]
    assert all(it == retentions[0] for it in retentions), (
        "Expected every collector of a registry to have the same retention, but got "
        + ", ".join(
            f"{collector.retention} for '{collector.key}'" for collector in collectors
        )
        + "."
    )


def steps_retained_by_all(collectors: Sequence[Collector]) -> range:
    return range(
        max(collector.retained_steps.start for collector in collectors),
        min(collector.retained_steps.stop for collector in collectors),
    )


def check_that_step_is_retained(step: int, *, by: Sequence[Collector]) -> None:
    for collector in by:
        if step < collector.retained_steps.start:
            raise DiscardedStepsError(
                f"Expected the collector of '{collector.key}' to retain step {step}, "
                f"but the collector retains only the steps {collector.retained_steps}. "
                f"The steps {range(step, collector.retained_steps.start)} were discarded."
            )
