from typing import Any, Callable, Protocol, Sequence
from dataclasses import dataclass
from functools import cached_property

from faran.collectors.retention import Retention, EveryStep


@dataclass(frozen=True)
class Lazy[T]:
    factory: Callable[[], T]

    @cached_property
    def value(self) -> T:
        return self.factory()


@dataclass
class History[T, RetentionT: Retention]:
    retention: RetentionT
    kept: Sequence[Lazy[T]] = ()
    count: int = 0

    def add(self, item: T) -> None:
        self.add_lazy(lambda: item)

    def add_lazy(self, factory: Callable[[], T]) -> None:
        self.kept = self.retention.add(Lazy(factory), to=self.kept)
        self.count += 1

    def head(self, *, steps: int) -> Sequence[T]:
        return [it.value for it in self.kept[:steps]]

    def tail(self, *, steps: int) -> Sequence[T]:
        assert steps >= 1, (
            f"Expected the tail to have at least one step, but got steps={steps}."
        )
        return [it.value for it in self.kept[-steps:]]


class HasHistory[T, RetentionT: Retention](Protocol):
    @property
    def _history(self) -> History[T, RetentionT]:
        """The items that the collector keeps, and the number of steps that the
        collector collected."""
        ...

    @property
    def key(self) -> str:
        """Key that the simulation data maps to the collected data."""
        ...


class HistoryMixin:
    def head[T](self: HasHistory[T, EveryStep], *, steps: int) -> Sequence[T]:
        """Returns the items of the first `steps` steps."""
        return self._history.head(steps=steps)

    def tail[T, R: Retention](self: HasHistory[T, R], *, steps: int) -> Sequence[T]:
        """Returns the items of the last `steps` kept steps."""
        return self._history.tail(steps=steps)

    def latest[T, R: Retention](self: HasHistory[T, R]) -> T:
        """Returns the item of the last step."""
        assert self._history.count > 0, (
            f"Expected at least one collected step in the collector of '{self.key}', "
            "but no step was collected."
        )
        return self._history.tail(steps=1)[0]

    @property
    def count(self: HasHistory[Any, Any]) -> int:
        """Number of collected steps, dropped steps included."""
        return self._history.count
