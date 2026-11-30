from typing import Iterator, NamedTuple
from collections import deque
from dataclasses import dataclass, field
from threading import Condition


class Batch(NamedTuple):
    frames: list[bytes]
    written: int


@dataclass
class VisualizationBroadcast:
    """Sends an encoded visualization to every browser that connects, even one that
    connects after the run started. Only the latest `frame_limit` frames are kept for
    browsers that have not read them yet."""

    data: bytes
    frame_limit: int
    frames: deque[bytes] = field(init=False)
    written: int = field(default=0, init=False)
    has_ended: bool = field(default=False, init=False)
    condition: Condition = field(default_factory=Condition, init=False)

    def __post_init__(self) -> None:
        self.frames = deque(maxlen=self.frame_limit)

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
