from dataclasses import dataclass, field

import numpy as np

from faran_visualizer import Rendering, render

from .arrays import Position, Positions
from .config import NAVIGATION_CONFIG


@dataclass(frozen=True)
class TrailPoint:
    x: float
    y: float
    step: int


@dataclass
class Trail:
    """The path the unicycle traveled. A segment fades out over the trail lifetime, in
    planner steps, after the step that added it."""

    points: list[TrailPoint] = field(default_factory=list)

    @property
    def fading(self) -> bool:
        return len(self.points) > 1

    def extend(self, *, start: Position, end: Position, step: int) -> None:
        """Adds the segment from `start` to `end` that the unicycle traveled in `step`."""
        if not self.points:
            self.points.append(trail_point(start, step=step))
        self.points.append(trail_point(end, step=step))

    def forget_faded(self, *, now: int) -> None:
        """Removes the points that have faded out completely at step `now`."""
        self.points = [
            it
            for it in self.points
            if age(it, now=now) < NAVIGATION_CONFIG.trail_lifetime
        ]

    def renderings(self, *, now: int) -> list[Rendering]:
        """Returns one rendering per age a segment can have at step `now`, oldest first,
        each with the segment of that age or with none."""
        segments = {
            age(end, now=now): segment_of(start, end)
            for start, end in zip(self.points, self.points[1:])
        }
        return [
            segment_rendering(segments.get(it, []), age=it)
            for it in reversed(range(NAVIGATION_CONFIG.trail_lifetime))
        ]


def trail_point(position: Position, *, step: int) -> TrailPoint:
    x, y = position.tolist()
    return TrailPoint(x=x, y=y, step=step)


def segment_of(start: TrailPoint, end: TrailPoint) -> list[Positions]:
    return [np.array([[start.x, start.y], [end.x, end.y]])]


def segment_rendering(strips: list[Positions], *, age: int) -> Rendering:
    return render.lines(
        name=f"trail-{age}",
        label="Traveled path",
        strips=strips,
        color=f"{NAVIGATION_CONFIG.taken_color}{visibility_byte(age):02x}",
        width=2.0,
    )


def age(point: TrailPoint, *, now: int) -> int:
    return now - point.step


def visibility_byte(age: int) -> int:
    return round(255 * max(0.0, 1.0 - age / NAVIGATION_CONFIG.trail_lifetime))
