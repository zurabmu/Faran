from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import anyio.to_thread


@contextmanager
def threadless() -> Iterator[None]:
    """Runs the work that anyio sends to a thread on the calling thread instead, since
    Pyodide has no threads."""
    with replaced(anyio.to_thread, "run_sync", run_in_calling_thread):
        yield


@contextmanager
def replaced(owner: object, name: str, replacement: object) -> Iterator[None]:
    """Replaces the attribute `name` of `owner` until the block ends."""
    original = getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


async def run_in_calling_thread(
    function: Callable[..., Any], *arguments: Any, **_: object
) -> Any:
    return function(*arguments)
