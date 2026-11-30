from typing import Iterator, NamedTuple
from collections import deque
from dataclasses import dataclass, field
from threading import Condition


class Batch(NamedTuple):
    parts: list[bytes]
    written: int


@dataclass
class ByteBuffer:
    """Bytes that are written in parts and read from other threads while they are
    written. The first part is always kept, and of the others only as many as `rest`
    holds."""

    first: bytes
    rest: deque[bytes]
    written: int = 0
    has_ended: bool = False
    condition: Condition = field(default_factory=Condition)

    def add(self, part: bytes) -> None:
        with self.condition:
            self.rest.append(part)
            self.written += 1
            self.condition.notify_all()

    def end(self) -> None:
        with self.condition:
            self.has_ended = True
            self.condition.notify_all()

    def read(self) -> Iterator[bytes]:
        yield self.first
        read_count = 0
        while (batch := self.parts_after(read_count)).parts:
            yield from batch.parts
            read_count = batch.written

    def parts_after(self, read_count: int) -> Batch:
        with self.condition:
            _ = self.condition.wait_for(
                lambda: self.written > read_count or self.has_ended
            )
            first_kept = self.written - len(self.rest)
            return Batch(
                parts=list(self.rest)[max(0, read_count - first_kept) :],
                written=self.written,
            )
