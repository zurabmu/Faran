from typing import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from faran_visualizer.visualization import Visualization


def view(visualizations: Sequence[Visualization], *, in_browser: bool) -> None:
    """Opens the visualizations in a new Rerun viewer and returns when it closes."""
    with TemporaryDirectory() as directory:
        recordings = [
            save_recording(visualization, index=index, into=Path(directory))
            for index, visualization in enumerate(visualizations)
        ]
        subprocess.run(
            [
                *rerun(),
                *(str(recording) for recording in recordings),
                *(["--web-viewer"] if in_browser else ["--port", "auto"]),
            ],
            check=True,
        )


def save_recording(visualization: Visualization, *, index: int, into: Path) -> Path:
    streams = into / f"{index}-streams.rrd"
    _ = streams.write_bytes(visualization.contents)
    return merge_streams(streams, into=into / f"{index}-{visualization.title}.rrd")


def merge_streams(streams: Path, *, into: Path) -> Path:
    subprocess.run(
        [*rerun(), "rrd", "merge", str(streams), "-o", str(into)],
        check=True,
        capture_output=True,
    )
    return into


def rerun() -> list[str]:
    return [sys.executable, "-m", "rerun"]
