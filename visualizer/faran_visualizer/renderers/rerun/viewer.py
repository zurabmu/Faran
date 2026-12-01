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
            write_recording(visualization, index=index, into=Path(directory))
            for index, visualization in enumerate(visualizations)
        ]
        subprocess.run(
            [
                *rerun(),
                *(str(recording) for recording in recordings),
                # NOTE: Without a port of its own, the viewer fails to start while
                # another Rerun viewer uses the default port.
                *(["--web-viewer"] if in_browser else ["--port", "auto"]),
            ],
            check=True,
        )


def write_recording(visualization: Visualization, *, index: int, into: Path) -> Path:
    streamed = into / f"{index}-streamed.rrd"
    recording = into / f"{index}-{visualization.title}.rrd"
    _ = streamed.write_bytes(visualization.contents)
    # NOTE: Each part that is streamed to a file is a Rerun stream of its own, and the
    # viewer cannot open a file of several streams. Merging joins them into one.
    subprocess.run(
        [*rerun(), "rrd", "merge", str(streamed), "-o", str(recording)],
        check=True,
        capture_output=True,
    )
    return recording


def rerun() -> list[str]:
    return [sys.executable, "-m", "rerun"]
