from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    Array,
    Distance,
    DistanceExtractor,
    StateSequence,
    ObstacleStates,
    SimulationData,
    Metric,
    Measurements,
)
from faran.collectors import access

from jaxtyping import Float, Bool

import numpy as np


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class CollisionMetricResult(Measurements):
    """Results of the collision metric.

    Attributes:
        distances: Signed distance between each ego part and the nearest obstacle at
            each time step, in meters.
        distance_threshold: Distance at or below which a collision is registered, in
            meters.
    """

    distances: Float[Array, "T V"]
    distance_threshold: float

    @cached_property
    def min_distances(self) -> Float[Array, " V"]:
        """Minimum distance of each ego part over all time steps."""
        return self.distances.min(axis=0)

    @cached_property
    def collisions(self) -> Bool[Array, "T V"]:
        """Whether each ego part collided at each time step."""
        return self.distances <= self.distance_threshold

    @cached_property
    def collision_detected(self) -> bool:
        """Whether any ego part collided at any time step."""
        return bool(self.collisions.any())

    def append(self, later: "CollisionMetricResult") -> "CollisionMetricResult":
        return CollisionMetricResult(
            distances=np.concatenate([self.distances, later.distances]),
            distance_threshold=self.distance_threshold,
        )


@dataclass(kw_only=True, frozen=True)
class CollisionMetric[StateBatchT, SampledObstacleStatesT](
    Metric[CollisionMetricResult, CollisionMetricResult]
):
    """The collision metric measures the distance between each ego part and the
    nearest obstacle at each time step."""

    distance: DistanceExtractor[StateBatchT, SampledObstacleStatesT, Distance]
    distance_threshold: float

    @staticmethod
    def create[S, SOS](
        *,
        distance_threshold: float,
        distance: DistanceExtractor[S, SOS, Distance],
    ) -> "CollisionMetric":
        """Creates a metric that measures the distances between the ego parts and the
        obstacles, and detects collisions.

        Args:
            distance_threshold: Distance at or below which a collision is
                registered, in meters.
            distance: Computes the signed distances between the ego parts and the
                obstacles.
        """
        return CollisionMetric(distance=distance, distance_threshold=distance_threshold)

    def measure(self, data: SimulationData) -> CollisionMetricResult:
        states = data(access.states.assume(StateSequence[StateBatchT]).require())
        obstacle_states = data(
            access.obstacle_states.assume(
                ObstacleStates[SampledObstacleStatesT]
            ).require()
        )

        measured_distances = self.distance(
            states=states.batched(), obstacle_states=obstacle_states.single()
        )

        distances = np.asarray(measured_distances).reshape(states.horizon, -1)

        return CollisionMetricResult(
            distances=distances, distance_threshold=self.distance_threshold
        )

    def result(self, measurements: CollisionMetricResult) -> CollisionMetricResult:
        return measurements

    @property
    def name(self) -> str:
        return "collision"
