from typing import Final

from faran_visualizer.renderers.rerun.charts import log_chart_styles, log_samples
from faran_visualizer.renderers.rerun.renderings import (
    Patterns,
    log_background,
    log_frame_renderings,
    log_scene_frame,
)
from faran_visualizer.renderers.rerun.info import log_info
from faran_visualizer.renderers.rerun.legend import log_legend
from faran_visualizer.renderers.rerun.layout import blueprint_for
from faran_visualizer.renderers.rerun.timeline import Timeline
from faran_visualizer.visualization import VisualizationData

import rerun as rr

APPLICATION_ID: Final = "faran"
NO_STEP: Final = -1


class RecordingLog:
    """Logs a visualization to a recording stream: the parts that stay the same for the
    whole run once, then each frame at its step."""

    def __init__(self, stream: rr.RecordingStream, *, data: VisualizationData) -> None:
        self._stream = stream
        self._data = data
        self._timeline = Timeline(time_step_size=data.time_step_size)
        self._patterns = Patterns.for_animation(data)

    def log_fixed_part(self, *, title: str) -> None:
        self._stream.send_blueprint(
            blueprint_for(self._data, timeline=self._timeline), make_default=True
        )
        self._stream.send_recording_name(title)
        log_scene_frame(self._stream)
        log_background(self._stream, self._data, patterns=self._patterns)
        log_legend(self._stream, self._data)
        log_chart_styles(self._stream, self._data)

    def log_frame(self, frame: VisualizationData.Frame) -> None:
        self._timeline.set_step(self._stream, step=frame.step)
        log_frame_renderings(self._stream, frame=frame, patterns=self._patterns)
        log_info(self._stream, frame=frame)
        log_samples(self._stream, self._data, frame=frame)


class RerunEncoder:
    """Encodes one visualization as a Rerun recording. A visualization starts with
    `encode`, and each frame after it continues the recording that `encode` started."""

    _stream: rr.RecordingStream
    _bytes: rr.BinaryStream
    _log: RecordingLog

    def __init__(self, *, title: str) -> None:
        self._title = title

    def encode(self, data: VisualizationData) -> bytes:
        self._stream = rr.RecordingStream(application_id=APPLICATION_ID)
        self._bytes = self._stream.binary_stream()
        self._log = RecordingLog(self._stream, data=data)
        self._log.log_fixed_part(title=self._title)
        for frame in data.frames:
            self._log.log_frame(frame)
        return self._read()

    def encode_frame(self, frame: VisualizationData.Frame) -> bytes:
        self._log.log_frame(frame)
        return self._read()

    def _read(self) -> bytes:
        return self._bytes.read() or b""


class RerunViewer:
    """A frame sink that starts the Rerun viewer once the first frame arrives. The viewer
    shows every frame as it arrives, and drops its oldest frames when it reaches its
    memory limit."""

    _stream: rr.RecordingStream
    _log: RecordingLog

    def __init__(self, *, title: str) -> None:
        self._title = title
        self._last_step = NO_STEP
        self._has_started = False

    def write(self, data: VisualizationData) -> None:
        if not self._has_started:
            self._start(data)

        for frame in data.frames:
            if frame.step > self._last_step:
                self._log.log_frame(frame)
                self._last_step = frame.step

    def close(self) -> None:
        if self._has_started:
            self._stream.flush()

    def _start(self, data: VisualizationData) -> None:
        self._stream = rr.RecordingStream(application_id=APPLICATION_ID)
        self._stream.spawn()
        self._log = RecordingLog(self._stream, data=data)
        self._log.log_fixed_part(title=self._title)
        self._has_started = True
