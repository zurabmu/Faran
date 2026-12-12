from typing import Protocol, Sequence
from dataclasses import dataclass


class Retention(Protocol):
    """Determines which steps a collector retains."""

    def add[T](self, item: T, *, to: Sequence[T]) -> Sequence[T]:
        """Returns the items to retain once `item` is added, in step order, given the
        items retained before `item`."""
        ...


@dataclass(frozen=True)
class EveryStep:
    """Retains the item of every step."""

    def add[T](self, item: T, *, to: Sequence[T]) -> Sequence[T]:
        return [*to, item]


@dataclass(frozen=True)
class LastSteps:
    """Retains the items of the last `count` steps."""

    count: int

    @staticmethod
    def create(*, steps: int) -> "LastSteps":
        """Creates a retention that retains the items of the last `steps` steps."""
        assert steps >= 1, (
            f"Expected a retention to retain at least one step, but got steps={steps}."
        )
        return LastSteps(count=steps)

    def add[T](self, item: T, *, to: Sequence[T]) -> Sequence[T]:
        return [*to, item][-self.count :]
