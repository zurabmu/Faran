from typing import Any, Callable, Protocol, Sequence
from dataclasses import dataclass
from functools import cached_property

from faran.collectors.retention import Retention


@dataclass(frozen=True)
class Lazy[T]:
    factory: Callable[[], T]

    @cached_property
    def value(self) -> T:
        return self.factory()


@dataclass
class History[T]:
    retention: Retention
    kept: Sequence[Lazy[T]] = ()
    count: int = 0

    def add(self, item: T) -> None:
        self.add_lazy(lambda: item)

    def add_lazy(self, factory: Callable[[], T]) -> None:
        self.kept = self.retention.add(Lazy(factory), to=self.kept)
        self.count += 1

    @property
    def kept_steps(self) -> range:
        return range(self.count - len(self.kept), self.count)

    def items(self, *, steps: range) -> Sequence[T]:
        kept_steps = self.kept_steps
        assert all(step in kept_steps for step in steps), (
            f"Expected the steps {steps} to be kept, but only the steps {kept_steps} "
            "are kept."
        )
        return [self.kept[step - kept_steps.start].value for step in steps]

    def head(self, *, steps: int) -> Sequence[T]:
        return [it.value for it in self.kept[:steps]]

    def tail(self, *, steps: int) -> Sequence[T]:
        assert steps >= 1, (
            f"Expected the tail to have at least one step, but got steps={steps}."
        )
        return [it.value for it in self.kept[-steps:]]


class HasHistory[T](Protocol):
    @property
    def _history(self) -> History[T]:
        """The items that the collector keeps, and the number of steps that the
        collector collected."""
        ...

    @property
    def key(self) -> str:
        """Key that the simulation data maps to the collected data."""
        ...


class HistoryMixin:
    def head[T](self: HasHistory[T], *, steps: int) -> Sequence[T]:
        """Returns the items of the first `steps` kept steps."""
        return self._history.head(steps=steps)

    def tail[T](self: HasHistory[T], *, steps: int) -> Sequence[T]:
        """Returns the items of the last `steps` kept steps."""
        return self._history.tail(steps=steps)

    def latest[T](self: HasHistory[T]) -> T:
        """Returns the item of the last step."""
        assert self._history.count > 0, (
            f"Expected at least one collected step in the collector of '{self.key}', "
            "but no step was collected."
        )
        return self._history.tail(steps=1)[0]

    def items[T](self: HasHistory[T], *, steps: range) -> Sequence[T]:
        return self._history.items(steps=steps)

    @property
    def kept_steps(self: HasHistory[Any]) -> range:
        return self._history.kept_steps

    @property
    def retention(self: HasHistory[Any]) -> Retention:
        return self._history.retention

    @property
    def count(self: HasHistory[Any]) -> int:
        return self._history.count
