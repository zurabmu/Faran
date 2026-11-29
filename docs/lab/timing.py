from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from time import perf_counter

import anyio


@dataclass
class Duration:
    seconds: float = 0.0

    @property
    def milliseconds(self) -> float:
        return self.seconds * 1000


@contextmanager
def timed() -> Iterator[Duration]:
    """Measures how long the block takes."""
    duration = Duration()
    started = perf_counter()
    try:
        yield duration
    finally:
        duration.seconds = perf_counter() - started


@asynccontextmanager
async def paced(*, interval: float) -> AsyncIterator[None]:
    """Makes the block take at least `interval` seconds."""
    with timed() as block:
        yield
    await anyio.sleep(max(0.0, interval - block.seconds))
