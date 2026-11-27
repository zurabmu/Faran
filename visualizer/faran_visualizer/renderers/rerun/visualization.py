from typing import Final
from pathlib import Path
from tempfile import TemporaryDirectory

from faran_visualizer.renderers.rerun.charts import log_charts
from faran_visualizer.renderers.rerun.renderings import (
    Patterns,
    log_background,
    log_frames,
    log_scene_frame,
)
from faran_visualizer.renderers.rerun.info import log_info
from faran_visualizer.renderers.rerun.legend import log_legend
from faran_visualizer.renderers.rerun.layout import blueprint_for
from faran_visualizer.renderers.rerun.timeline import Timeline
from faran_visualizer.visualization import VisualizationData

import rerun as rr

APPLICATION_ID: Final = "faran"


def encoded(data: VisualizationData, *, title: str) -> bytes:
    """Returns the visualization data as a Rerun recording that the viewer shows as `title`."""
    with TemporaryDirectory() as directory:
        recording = Path(directory) / "visualization.rrd"
        save(data, title=title, to=recording)
        return recording.read_bytes()


def save(data: VisualizationData, *, title: str, to: Path) -> None:
    timeline = Timeline(step_count=len(data.frames), time_step=data.time_step)
    patterns = Patterns.for_animation(data)
    stream = rr.RecordingStream(application_id=APPLICATION_ID)

    stream.save(to, default_blueprint=blueprint_for(data, timeline=timeline))
    stream.send_recording_name(title)
    log_scene_frame(stream)
    log_background(stream, data, patterns=patterns)
    log_frames(stream, data, timeline=timeline, patterns=patterns)
    log_info(stream, data, timeline=timeline)
    log_charts(stream, data, timeline=timeline)
    log_legend(stream, data)
    stream.flush()
    stream.disconnect()
