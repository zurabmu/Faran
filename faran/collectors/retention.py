from typing import Protocol, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RetentionUpdate[T]:
    """The items that a retention retains and discards once an item is added.

    Attributes:
        retained: Items to retain, in step order.
        discarded: Items to discard, in step order.
    """

    retained: Sequence[T]
    discarded: Sequence[T]


class Retention(Protocol):
    """Determines which steps a collector retains."""

    def add[T](self, item: T, *, to: Sequence[T]) -> RetentionUpdate[T]:
        """Returns the items to retain and the items to discard once `item` is added,
        given the items retained before `item`."""
        ...


@dataclass(frozen=True)
class EveryStep:
    """Retains the item of every step."""

    def add[T](self, item: T, *, to: Sequence[T]) -> RetentionUpdate[T]:
        return RetentionUpdate(retained=[*to, item], discarded=[])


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

    def add[T](self, item: T, *, to: Sequence[T]) -> RetentionUpdate[T]:
        items = [*to, item]

        return RetentionUpdate(
            retained=items[-self.count :], discarded=items[: -self.count]
        )
