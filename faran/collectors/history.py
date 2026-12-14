from typing import Any, Callable, Protocol, Sequence
from dataclasses import dataclass, field
from functools import cached_property

from faran.collectors.retention import Retention
from faran.collectors.registry import OnDiscardCallback


@dataclass(frozen=True)
class Lazy[T]:
    factory: Callable[[], T]

    @cached_property
    def value(self) -> T:
        return self.factory()


@dataclass
class History[T]:
    retention: Retention
    retained: Sequence[Lazy[T]] = ()
    count: int = 0
    discard_callbacks: list[OnDiscardCallback] = field(default_factory=list)

    def add(self, item: T) -> None:
        self.add_lazy(lambda: item)

    def add_lazy(self, factory: Callable[[], T]) -> None:
        update = self.retention.add(Lazy(factory), to=self.retained)

        if update.discarded:
            self.notify_discarding()

        self.retained = update.retained
        self.count += 1

    def on_discarding(self, callback: OnDiscardCallback) -> None:
        self.discard_callbacks.append(callback)

    def notify_discarding(self) -> None:
        for callback in self.discard_callbacks:
            callback()

    @property
    def retained_steps(self) -> range:
        return range(self.count - len(self.retained), self.count)

    def items(self, *, steps: range) -> Sequence[T]:
        retained_steps = self.retained_steps
        assert all(step in retained_steps for step in steps), (
            f"Expected the steps {steps} to be retained, but only the steps {retained_steps} "
            "are retained."
        )
        return [self.retained[step - retained_steps.start].value for step in steps]

    def head(self, *, steps: int) -> Sequence[T]:
        return [it.value for it in self.retained[:steps]]

    def tail(self, *, steps: int) -> Sequence[T]:
        assert steps >= 1, (
            f"Expected the tail to have at least one step, but got steps={steps}."
        )
        return [it.value for it in self.retained[-steps:]]


class HasHistory[T](Protocol):
    @property
    def _history(self) -> History[T]:
        """The items that the collector retains, and the number of steps that the
        collector collected."""
        ...

    @property
    def key(self) -> str:
        """Key that the simulation data maps to the collected data."""
        ...


class HistoryMixin:
    def on_discarding(self: HasHistory[Any], callback: OnDiscardCallback) -> None:
        self._history.on_discarding(callback)

    def head[T](self: HasHistory[T], *, steps: int) -> Sequence[T]:
        return self._history.head(steps=steps)

    def tail[T](self: HasHistory[T], *, steps: int) -> Sequence[T]:
        return self._history.tail(steps=steps)

    def latest[T](self: HasHistory[T]) -> T:
        assert self._history.count > 0, (
            f"Expected at least one collected step in the collector of '{self.key}', "
            "but no step was collected."
        )
        return self._history.tail(steps=1)[0]

    def items[T](self: HasHistory[T], *, steps: range) -> Sequence[T]:
        return self._history.items(steps=steps)

    @property
    def retained_steps(self: HasHistory[Any]) -> range:
        return self._history.retained_steps

    @property
    def retention(self: HasHistory[Any]) -> Retention:
        return self._history.retention

    @property
    def count(self: HasHistory[Any]) -> int:
        return self._history.count
