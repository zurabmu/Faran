from typing import Final
from dataclasses import dataclass
from pathlib import Path

import msgspec

FIRST_LINE: Final = b"FARAN VISUALIZATION\n"
LINE_END: Final = b"\n"
QUOTED_BYTES: Final = 80


class UnknownVisualizationError(ValueError):
    """The error raised when a file is not a visualization file that one of the
    renderers can open."""


class Header(msgspec.Struct):
    renderer: str


@dataclass(frozen=True)
class Stored:
    renderer: str
    contents: bytes


def with_header(contents: bytes, *, renderer: str) -> bytes:
    header = msgspec.json.encode(Header(renderer=renderer))
    return FIRST_LINE + header + LINE_END + contents


def without_header(data: bytes, *, path: Path) -> Stored:
    if not data.startswith(FIRST_LINE):
        raise UnknownVisualizationError(
            f"Expected {path} to start with the line {FIRST_LINE!r}, "
            f"but it starts with {data[: len(FIRST_LINE)]!r}."
        )
    header, _, contents = data.removeprefix(FIRST_LINE).partition(LINE_END)
    return Stored(renderer=header_from(header, path=path).renderer, contents=contents)


def header_from(line: bytes, *, path: Path) -> Header:
    try:
        return msgspec.json.decode(line, type=Header)
    except msgspec.DecodeError as error:
        raise UnknownVisualizationError(
            f'Expected the second line of {path} to be like {{"renderer": "<name>"}}, '
            f"but it is {line[:QUOTED_BYTES]!r}: {error}"
        ) from error
