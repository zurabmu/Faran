from typing import AsyncIterator, Iterable
from dataclasses import dataclass
from types import TracebackType
import math

from faran_visualizer.visualization.description import FrameProvider

import anyio


@dataclass(frozen=True)
class IterableFrames[F]:
    iterable: Iterable[F]

    async def __call__(self) -> AsyncIterator[F]:
        for frame in self.iterable:
            yield frame


class FrameStream[F]:
    """Frames that a running simulation writes while a visualizer reads them on the same
    event loop. Leaving a `with` block closes the stream."""

    def __init__(self) -> None:
        self._sender, self._receiver = anyio.create_memory_object_stream[F](
            max_buffer_size=math.inf
        )

    def __enter__(self) -> "FrameStream[F]":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def write(self, frame: F) -> None:
        """Adds the frame of the next step."""
        self._sender.send_nowait(frame)

    def close(self) -> None:
        """Ends the frames, so the visualizer finishes once it has read them."""
        self._sender.close()

    async def __call__(self) -> AsyncIterator[F]:
        async with self._receiver:
            async for frame in self._receiver:
                yield frame


class frames:
    @staticmethod
    def of[F](iterable: Iterable[F]) -> FrameProvider[F]:
        """Provides the frames of a run that already finished, one per step."""
        return IterableFrames(iterable)

    @staticmethod
    def stream[F]() -> FrameStream[F]:
        """Provides the frames that a running simulation writes."""
        return FrameStream()
