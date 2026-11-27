from typing import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from faran_visualizer.visualization import Visualization


def view(visualizations: Sequence[Visualization], *, in_browser: bool) -> None:
    """Opens the visualizations in the Rerun viewer and returns when it closes."""
    with TemporaryDirectory() as directory:
        recordings = [
            write_recording(visualization, index=index, into=Path(directory))
            for index, visualization in enumerate(visualizations)
        ]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rerun",
                *(str(recording) for recording in recordings),
                *(["--web-viewer"] if in_browser else []),
            ],
            check=True,
        )


def write_recording(visualization: Visualization, *, index: int, into: Path) -> Path:
    recording = into / f"{index}-{visualization.title}.rrd"
    _ = recording.write_bytes(visualization.contents)
    return recording
