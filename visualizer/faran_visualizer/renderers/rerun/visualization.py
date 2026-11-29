from typing import Final
from dataclasses import dataclass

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
from faran_visualizer.visualization import VisualizationData, WrittenFrames

import rerun as rr

APPLICATION_ID: Final = "faran"


@dataclass(frozen=True)
class RecordingLog:
    """Logs a visualization to a recording stream."""

    stream: rr.RecordingStream
    data: VisualizationData
    timeline: Timeline
    patterns: Patterns

    @staticmethod
    def create(
        stream: rr.RecordingStream, *, data: VisualizationData
    ) -> "RecordingLog":
        return RecordingLog(
            stream=stream,
            data=data,
            timeline=Timeline(time_step_size=data.time_step_size),
            patterns=Patterns.of(data),
        )

    def log_fixed_part(self, *, title: str) -> None:
        self.stream.send_blueprint(
            blueprint_for(self.data, timeline=self.timeline), make_default=True
        )
        self.stream.send_recording_name(title)
        log_scene_frame(self.stream)
        log_background(self.stream, self.data, patterns=self.patterns)
        log_legend(self.stream, self.data)
        log_chart_styles(self.stream, self.data)

    def log_frame(self, frame: VisualizationData.Frame) -> None:
        self.timeline.set_step(self.stream, step=frame.step)
        log_frame_renderings(self.stream, frame=frame, patterns=self.patterns)
        log_info(self.stream, frame=frame)
        log_samples(self.stream, self.data, frame=frame)


@dataclass(frozen=True)
class RerunEncoder:
    """Encodes one visualization as a Rerun recording."""

    title: str
    stream: rr.RecordingStream
    output: rr.BinaryStream

    @staticmethod
    def create(*, title: str) -> "RerunEncoder":
        stream = rr.RecordingStream(application_id=APPLICATION_ID)
        return RerunEncoder(title=title, stream=stream, output=stream.binary_stream())

    def encode(self, data: VisualizationData) -> bytes:
        log = RecordingLog.create(self.stream, data=data)
        log.log_fixed_part(title=self.title)
        for frame in data.frames:
            log.log_frame(frame)
        return self.read()

    def encode_frame(
        self, frame: VisualizationData.Frame, *, data: VisualizationData
    ) -> bytes:
        RecordingLog.create(self.stream, data=data).log_frame(frame)
        return self.read()

    def read(self) -> bytes:
        return self.output.read() or b""


@dataclass(frozen=True)
class RerunViewer:
    """A frame sink that shows the frames in the Rerun viewer."""

    title: str
    stream: rr.RecordingStream
    written: WrittenFrames

    @staticmethod
    def spawn(*, title: str) -> "RerunViewer":
        stream = rr.RecordingStream(application_id=APPLICATION_ID)
        stream.spawn()
        return RerunViewer(title=title, stream=stream, written=WrittenFrames())

    def write(self, data: VisualizationData) -> None:
        log = RecordingLog.create(self.stream, data=data)
        if self.written.is_empty:
            log.log_fixed_part(title=self.title)
        for frame in self.written.take_new(data.frames):
            log.log_frame(frame)

    def close(self) -> None:
        self.stream.flush()
