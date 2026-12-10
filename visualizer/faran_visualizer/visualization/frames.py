from typing import AsyncIterator, Iterable, NamedTuple
from dataclasses import dataclass
from types import TracebackType
import math

from faran_visualizer.visualization.description import (
    FrameProvider,
    VisualizationDescription,
)

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream


@dataclass(frozen=True)
class IterableFrames[F]:
    iterable: Iterable[F]

    async def __call__(self) -> AsyncIterator[F]:
        for frame in self.iterable:
            yield frame


@dataclass(frozen=True)
class FrameStream[F]:
    """A stream of frames. Each frame is visualized as soon as the frame is written to
    the stream. Leaving a `with` block closes the stream."""

    sender: MemoryObjectSendStream[F]
    receiver: MemoryObjectReceiveStream[F]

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
        self.sender.send_nowait(frame)

    def close(self) -> None:
        """Closes the stream. The visualizer finishes after the frames written before
        `close` are visualized."""
        self.sender.close()

    async def __call__(self) -> AsyncIterator[F]:
        async with self.receiver:
            async for frame in self.receiver:
                yield frame


class NumberedFrame[F](NamedTuple):
    step: int
    frame: F


async def numbered[F](frames: AsyncIterator[F]) -> AsyncIterator[NumberedFrame[F]]:
    step = 0
    async for frame in frames:
        yield NumberedFrame(step=step, frame=frame)
        step += 1


class frames:
    @staticmethod
    def of[F](iterable: Iterable[F]) -> FrameProvider[F]:
        """Provides the frames of a run that already finished, one per step."""
        return IterableFrames(iterable)

    @staticmethod
    def empty(count: int = 1) -> "FrameProvider[VisualizationDescription.Frame]":
        """Provides `count` frames that show only the background."""
        return IterableFrames([VisualizationDescription.Frame()] * count)

    @staticmethod
    def stream[F = VisualizationDescription.Frame](
        *, of: type[F] = VisualizationDescription.Frame
    ) -> FrameStream[F]:
        """Provides the frames that are written to the returned stream. `of` is the type
        of the frames."""
        sender, receiver = anyio.create_memory_object_stream[F](
            max_buffer_size=math.inf
        )
        return FrameStream(sender=sender, receiver=receiver)
