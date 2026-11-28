from typing import Final, Sequence
from dataclasses import dataclass
from pathlib import Path
import os

from faran_visualizer.visualization import (
    Encoder,
    Renderer,
    Visualization,
    VisualizationData,
)
from faran_visualizer.storage.header import (
    UnknownVisualizationError,
    with_header,
    without_header,
)

EXTENSION: Final = ".frn"
NO_STEP: Final = -1


@dataclass(frozen=True)
class Loaded:
    renderer: Renderer
    visualization: Visualization


def path_in(directory: Path, *, key: str) -> Path:
    """Returns the path of the visualization file saved under `key` in `directory`."""
    return directory / f"{key}{EXTENSION}"


class FileSink:
    """Keeps a visualization file of `renderer` up to date with the frames written to it,
    titled with the file's name without its extension. It appends new frames, and
    rewrites the file with the kept frames once it holds more frames that are no longer
    kept than kept frames, and once more when it closes."""

    _latest: VisualizationData
    _encoder: Encoder

    def __init__(self, path: Path, *, renderer: Renderer) -> None:
        self._path = path
        self._renderer = renderer
        self._encoder = renderer.encoder(title=path.stem)
        self._written_count = 0
        self._last_step = NO_STEP
        self._has_started = False

    def write(self, data: VisualizationData) -> None:
        if not self._has_started:
            self._rewrite(data)
            return

        self._append([it for it in data.frames if it.step > self._last_step])
        self._latest = data
        if self._unkept_count > len(data.frames):
            self._rewrite(data)

    def close(self) -> None:
        if self._has_started and self._unkept_count > 0:
            self._rewrite(self._latest)

    @property
    def _unkept_count(self) -> int:
        return self._written_count - len(self._latest.frames)

    def _rewrite(self, data: VisualizationData) -> None:
        self._encoder = self._renderer.encoder(title=self._path.stem)
        contents = with_header(self._encoder.encode(data), renderer=self._renderer.name)
        replace_contents(self._path, contents=contents)
        self._latest = data
        self._written_count = len(data.frames)
        self._last_step = last_step_of(data.frames, after=NO_STEP)
        self._has_started = True

    def _append(self, frames: Sequence[VisualizationData.Frame]) -> None:
        with self._path.open("ab") as file:
            for frame in frames:
                _ = file.write(self._encoder.encode_frame(frame))
        self._written_count += len(frames)
        self._last_step = last_step_of(frames, after=self._last_step)


def load(path: Path, *, renderers: Sequence[Renderer]) -> Loaded:
    """Reads a visualization file together with the one of `renderers` that saved it.

    Raises:
        UnknownVisualizationError: If the file is not a visualization file, or none
            of `renderers` saved it.
    """
    stored = without_header(path.read_bytes(), path=path)
    return Loaded(
        renderer=renderer_named(stored.renderer, renderers=renderers, path=path),
        visualization=Visualization(title=path.stem, contents=stored.contents),
    )


def replace_contents(path: Path, *, contents: bytes) -> None:
    # NOTE: Renaming a complete file over the old one means a reader never sees half a file.
    temporary = path.with_name(f"{path.name}.partial")
    _ = temporary.write_bytes(contents)
    os.replace(temporary, path)


def last_step_of(frames: Sequence[VisualizationData.Frame], *, after: int) -> int:
    return max((frame.step for frame in frames), default=after)


def renderer_named(name: str, *, renderers: Sequence[Renderer], path: Path) -> Renderer:
    for renderer in renderers:
        if renderer.name == name:
            return renderer
    raise UnknownVisualizationError(
        f"Expected {path} to be saved by one of the renderers "
        f"{', '.join(renderer.name for renderer in renderers)}, "
        f"but it was saved by '{name}'."
    )
