from typing import Any
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    Time,
    jaxtyped,
    Array,
    StateSequence,
    SimulationData,
    Metric,
    Measurements,
    Positions,
    LongitudinalPositions,
    PositionExtractor,
    Path,
)
from faran.collectors import access
from faran.metrics.measurements import GrowingArray

from numtypes import array
from jaxtyping import Float, Bool

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class TaskCompletionMetricResult:
    """Results of the task completion metric.

    Attributes:
        completion: Whether the vehicle was within the distance threshold of the goal
            at each time step.
        completion_time: Time at which the goal was first reached, in seconds, or
            infinity when the goal was never reached.
        stretch: Ratio of the distance traveled to the length of the reference path.
        completed_part: Number of completed laps along the reference path, plus the
            completed fraction of the current lap, between 0 and 1. A new lap starts
            when the longitudinal position drops by more than the lap detection
            threshold of the metric.
    """

    completion: Bool[Array, " T"]
    completion_time: float
    stretch: float
    completed_part: float

    @cached_property
    def completed(self) -> bool:
        """Whether the goal was reached at any time step."""
        return bool(self.completion.any())


@dataclass(kw_only=True, frozen=True)
class TaskCompletionMeasurements(Measurements):
    positions: GrowingArray
    longitudinal_positions: GrowingArray

    def append(
        self, later: "TaskCompletionMeasurements"
    ) -> "TaskCompletionMeasurements":
        return TaskCompletionMeasurements(
            positions=self.positions.append(later.positions),
            longitudinal_positions=self.longitudinal_positions.append(
                later.longitudinal_positions
            ),
        )


@dataclass(kw_only=True, frozen=True)
class TaskCompletionMetric[
    StateBatchT,
    PositionsT: Positions,
    LongitudinalT: LongitudinalPositions,
](Metric[TaskCompletionMeasurements, TaskCompletionMetricResult]):
    """The task completion metric checks whether the vehicle reached the end of the
    reference path, and measures the progress along the path."""

    reference: Path[Any, Any, PositionsT, Any, LongitudinalT]
    goal_position: Float[Array, "2"]
    optimal_distance: float
    path_length: float
    distance_threshold: float
    lap_detection_threshold: float
    time: Time
    position_extractor: PositionExtractor[StateBatchT, PositionsT]

    @staticmethod
    def create[S, P: Positions, L: LongitudinalPositions](
        *,
        reference: Path[Any, Any, P, Any, L],
        distance_threshold: float,
        time: Time,
        position_extractor: PositionExtractor[S, P],
        lap_detection_threshold: float = 0.5,
    ) -> "TaskCompletionMetric[S, P, L]":
        """Creates a metric that tracks the progress along the reference path and
        checks whether the vehicle reached the end of the path.

        Args:
            reference: Reference path, whose end is the goal. Must have a
                positive length.
            distance_threshold: Distance to the goal within which the goal counts as
                reached, in meters.
            time: The time configuration of the collected states.
            position_extractor: Extracts the positions from the collected states.
            lap_detection_threshold: Drop in progress, as a fraction of the path
                length, that counts as starting a new lap.
        """
        assert reference.natural_length > 0.0, (
            f"Reference path must have positive length, got {reference.natural_length}."
        )

        return TaskCompletionMetric(
            reference=reference,
            goal_position=array(reference.end, shape=(2,)),
            optimal_distance=reference.natural_length,
            path_length=reference.path_length,
            distance_threshold=distance_threshold,
            time=time,
            position_extractor=position_extractor,
            lap_detection_threshold=lap_detection_threshold,
        )

    def measure(self, data: SimulationData) -> TaskCompletionMeasurements:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        positions = self.position_extractor(states.batched())
        longitudinal_positions = self.reference.longitudinal(positions)

        return TaskCompletionMeasurements(
            positions=GrowingArray.of(np.asarray(positions)[..., 0]),
            longitudinal_positions=GrowingArray.of(
                np.asarray(longitudinal_positions)[:, 0]
            ),
        )

    def result(
        self, measurements: TaskCompletionMeasurements
    ) -> TaskCompletionMetricResult:
        positions = measurements.positions.array

        return TaskCompletionMetricResult(
            completion=(completion := self._compute_completion(positions)),
            completion_time=self._compute_completion_time(completion),
            stretch=self._compute_stretch(positions),
            completed_part=self._compute_completed_part(
                measurements.longitudinal_positions.array
            ),
        )

    @property
    def name(self) -> str:
        return "task-completion"

    def _compute_completion(self, positions: Float[Array, "T 2"]) -> Bool[Array, " T"]:
        distances_from_goal = np.linalg.norm(positions - self.goal_position, axis=1)
        return distances_from_goal <= self.distance_threshold

    def _compute_completion_time(self, completion: Bool[Array, " T"]) -> float:
        return (
            float(self.time.at(int(np.argmax(completion))))
            if completion.any()
            else float("inf")
        )

    def _compute_stretch(self, positions: Float[Array, "_ 2"]) -> float:
        traversed_distance = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()

        return float(traversed_distance / self.optimal_distance)

    def _compute_completed_part(
        self, longitudinal_positions: Float[Array, " T"]
    ) -> float:
        normalized = longitudinal_positions / self.path_length
        clamped = np.clip(normalized, 0.0, 1.0)

        if len(normalized) < 2:
            return float(clamped[-1])

        differences = np.diff(normalized)
        wrap_arounds = differences < -self.lap_detection_threshold
        lap_count = int(np.sum(wrap_arounds))

        return float(lap_count + clamped[-1])
