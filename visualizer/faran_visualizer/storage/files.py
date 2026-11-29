from typing import Final, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import os

from faran_visualizer.visualization import (
    Encoder,
    Renderer,
    Visualization,
    VisualizationData,
    HandledFrames,
)
from faran_visualizer.storage.header import (
    UnknownVisualizationError,
    with_header,
    without_header,
)

EXTENSION: Final = ".frn"


@dataclass(frozen=True)
class Loaded:
    renderer: Renderer
    visualization: Visualization


def path_in(directory: Path, *, key: str) -> Path:
    """Returns the path of the visualization file saved under `key` in `directory`."""
    return directory / f"{key}{EXTENSION}"


@dataclass
class FileSink:
    """Keeps a visualization file of `renderer` up to date with the frames written to
    the sink, titled with the file's name without its extension."""

    path: Path
    renderer: Renderer
    handled: HandledFrames = field(default_factory=HandledFrames)
    file_frame_count: int = 0
    encoder: Encoder = field(init=False)
    latest: VisualizationData = field(init=False)

    def write(self, data: VisualizationData) -> None:
        if self.handled.is_empty:
            self.rewrite(data)
            return

        self.append(self.handled.take_unhandled(data.frames), data=data)
        if self.unkept_count > len(data.frames):
            self.rewrite(data)

    def close(self) -> None:
        if not self.handled.is_empty and self.unkept_count > 0:
            self.rewrite(self.latest)

    @property
    def unkept_count(self) -> int:
        return self.file_frame_count - len(self.latest.frames)

    def rewrite(self, data: VisualizationData) -> None:
        self.encoder = self.renderer.encoder(title=self.path.stem)
        contents = with_header(self.encoder.encode(data), renderer=self.renderer.name)
        replace_contents(self.path, contents=contents)
        self.latest = data
        self.file_frame_count = len(data.frames)
        _ = self.handled.take_unhandled(data.frames)

    def append(
        self, frames: Sequence[VisualizationData.Frame], *, data: VisualizationData
    ) -> None:
        with self.path.open("ab") as file:
            for frame in frames:
                _ = file.write(self.encoder.encode_frame(frame, data=data))
        self.latest = data
        self.file_frame_count += len(frames)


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


def renderer_named(name: str, *, renderers: Sequence[Renderer], path: Path) -> Renderer:
    for renderer in renderers:
        if renderer.name == name:
            return renderer
    raise UnknownVisualizationError(
        f"Expected {path} to be saved by one of the renderers "
        f"{', '.join(renderer.name for renderer in renderers)}, "
        f"but it was saved by '{name}'."
    )
