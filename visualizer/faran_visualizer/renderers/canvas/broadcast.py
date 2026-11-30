from typing import Iterator, NamedTuple
from collections import deque
from dataclasses import dataclass, field
from threading import Condition


class Batch(NamedTuple):
    frames: list[bytes]
    written: int


@dataclass
class VisualizationBroadcast:
    """Sends an encoded visualization to every browser that connects."""

    data: bytes
    frames: deque[bytes]
    written: int = 0
    has_ended: bool = False
    condition: Condition = field(default_factory=Condition)

    @staticmethod
    def create(*, data: bytes, frame_limit: int) -> "VisualizationBroadcast":
        return VisualizationBroadcast(data=data, frames=deque(maxlen=frame_limit))

    def add_frame(self, frame: bytes) -> None:
        with self.condition:
            self.frames.append(frame)
            self.written += 1
            self.condition.notify_all()

    def end(self) -> None:
        with self.condition:
            self.has_ended = True
            self.condition.notify_all()

    def read(self) -> Iterator[bytes]:
        yield self.data
        read_count = 0
        while (batch := self.frames_after(read_count)).frames:
            yield from batch.frames
            read_count = batch.written

    def frames_after(self, read_count: int) -> Batch:
        with self.condition:
            _ = self.condition.wait_for(
                lambda: self.written > read_count or self.has_ended
            )
            first_kept = self.written - len(self.frames)
            return Batch(
                frames=list(self.frames)[max(0, read_count - first_kept) :],
                written=self.written,
            )
