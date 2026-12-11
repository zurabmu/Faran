from typing import Protocol, Sequence
from dataclasses import dataclass


class Retention(Protocol):
    """Determines which steps a collector keeps."""

    def add[T](self, item: T, *, to: Sequence[T]) -> Sequence[T]:
        """Returns the items to keep once `item` is added, in step order, given the
        items kept before `item`."""
        ...


@dataclass(frozen=True)
class EveryStep:
    """Keeps the item of every step."""

    def add[T](self, item: T, *, to: Sequence[T]) -> Sequence[T]:
        return [*to, item]


@dataclass(frozen=True)
class LastSteps:
    """Keeps the items of the last `count` steps."""

    count: int

    @staticmethod
    def create(*, steps: int) -> "LastSteps":
        """Creates a retention that keeps the items of the last `steps` steps."""
        assert steps >= 1, (
            f"Expected a retention to keep at least one step, but got steps={steps}."
        )
        return LastSteps(count=steps)

    def add[T](self, item: T, *, to: Sequence[T]) -> Sequence[T]:
        return [*to, item][-self.count :]
