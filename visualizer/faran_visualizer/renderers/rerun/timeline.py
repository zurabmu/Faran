from typing import Final
from dataclasses import dataclass

import rerun as rr
import rerun.blueprint as rrb
from faran.types import Time

STEP_TIMELINE: Final = "step"
TIME_TIMELINE: Final = "time"


@dataclass(kw_only=True, frozen=True)
class Timeline:
    time: Time

    def set_step(self, stream: rr.RecordingStream, *, step: int) -> None:
        stream.set_time(STEP_TIMELINE, sequence=step)
        stream.set_time(TIME_TIMELINE, duration=self.time.at(step))

    def time_panel(self) -> rrb.TimePanel:
        return rrb.TimePanel(timeline=TIME_TIMELINE)
