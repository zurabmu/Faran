from warnings import warn
from typing import Protocol, Sequence, Any, Callable
from dataclasses import dataclass

from faran.types import SimulationData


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

    def collected(self, *, take: int) -> Sequence[T]:
        """Returns the first `take` collected items."""
        ...

    @property
    def count(self) -> int:
        """Number of collected items."""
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


class HasList[T](Protocol):
    @property
    def _collected(self) -> list[T]:
        """Collected items, in the order of collection."""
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


class ListCollectorMixin:
    def collected[T](self: HasList[T], *, take: int) -> Sequence[T]:
        return self._collected[:take]

    @property
    def count(self: HasList[Any]) -> int:
        return len(self._collected)


@dataclass
class CollectorRegistry:
    """The collector registry combines the data of several collectors into one set of
    simulation data."""

    collectors: tuple[Collector, ...]
    _data: SimulationData | None

    @staticmethod
    def of(*args: Collector) -> "CollectorRegistry":
        """Creates a registry of the given collectors."""
        registry = CollectorRegistry(collectors=(), _data=None)
        registry.collectors = tuple(
            registry._with_callback(collector)
            for collector in args
            if collector is not None
        )

        return registry

    def on_modified(self, callback: OnModifyCallback) -> None:
        """Registers a callback that runs whenever any of the collectors collects new data."""
        for collector in self.collectors:
            collector.on_modified(callback)

    @property
    def data(self) -> SimulationData:
        """Simulation data that maps the key of each collector to the data of the
        collector. The data of every collector is cut to the number of items of the
        collector with the fewest items. Collectors without data are left out.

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
        time_step_count = min(collector.count for collector in collectors)

        return SimulationData.create(
            {
                collector.key: collector.transformer(
                    collector.collected(take=time_step_count)
                )
                for collector in collectors
            }
        )

    def _with_callback(self, collector: Collector) -> Collector:
        collector.on_modified(self._modified)
        return collector
