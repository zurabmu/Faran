from warnings import warn
from typing import Protocol, Sequence, Any, Callable
from dataclasses import dataclass

from faran.types import SimulationData
from faran.collectors.retention import Retention


type OnModifyCallback = Callable[[], None]


class NoCollectedDataWarning(RuntimeWarning):
    """Warning issued when a collector of a registry has collected no data."""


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

    @property
    def data(self) -> SimulationData:
        """Simulation data that maps the key of each collector to the data of the
        collector. The data of every collector is cut to the steps that every
        collector retained. Collectors without data are left out.

        Warns:
            NoCollectedDataWarning: For each collector that has not collected any data.
        """
        if self._data is None:
            self._data = self._collect_data()

        return self._data

    def _modified(self) -> None:
        self._data = None

    def _collect_data(self) -> SimulationData:
        for collector in self.collectors:
            if collector.count == 0:
                warn(
                    f"Collector for key '{collector.key}' has not collected any data.",
                    NoCollectedDataWarning,
                )

        collectors = [it for it in self.collectors if it.count > 0]
        steps = steps_retained_by_all(collectors)

        return SimulationData.create(
            {
                collector.key: collector.transformer(collector.items(steps=steps))
                for collector in collectors
            }
        )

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
