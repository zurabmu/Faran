from typing import cast
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    DataType,
    Distance,
    ControlInputBatch,
    CostFunction,
    ObstacleStates,
    ObstacleStateSampler,
    SampleCostFunction,
    NumPyCosts,
    NumPyObstacleStateProvider,
    NumPyObstacleStateSampler,
    NumPyDistanceExtractor,
    NumPyRisk,
    NumPyRiskMetric,
)
from faran.states import NumPySimpleCosts

from numtypes import D
from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPyDistance(Distance):
    """The signed distance between each of the V parts of the ego vehicle and the nearest
    obstacle, for T time steps, M rollouts and N samples of the obstacle states."""

    _array: Float[Array, "T V M N"]

    @staticmethod
    def create(array: Float[Array, "T V M N"]) -> "NumPyDistance":
        return NumPyDistance(array)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T V M N"]:
        return self.array

    @property
    def horizon(self) -> int:
        return self._array.shape[0]

    @property
    def vehicle_parts(self) -> int:
        return self._array.shape[1]

    @property
    def rollout_count(self) -> int:
        return self._array.shape[2]

    @property
    def sample_count(self) -> int:
        return self._array.shape[3]

    @property
    def array(self) -> Float[Array, "T V M N"]:
        return self._array


class NumPyNoMetric:
    """Computes the collision cost for a single sample that the sampler draws from the
    obstacle states."""

    @staticmethod
    def create() -> "NumPyNoMetric":
        return NumPyNoMetric()

    def compute[StateT, ObstacleStateT, SampledObstacleStateT](
        self,
        cost_function: SampleCostFunction[
            StateT, SampledObstacleStateT, Float[Array, "T M _"]
        ],
        *,
        states: StateT,
        obstacle_states: ObstacleStateT,
        sampler: ObstacleStateSampler[ObstacleStateT, SampledObstacleStateT],
    ) -> NumPyRisk:
        samples = sampler(obstacle_states, count=1)
        return NumPyRisk(cost_function(states=states, samples=samples).squeeze(axis=-1))

    @property
    def name(self) -> str:
        return "No Metric"


@dataclass(kw_only=True, frozen=True)
class NumPyCollisionCost[
    StateT,
    ObstacleStatesT: ObstacleStates,
    SampledObstacleStatesT,
    DistanceT: NumPyDistance,
](CostFunction[ControlInputBatch, StateT, NumPyCosts]):
    """Penalizes rollouts in which a part of the ego vehicle comes closer to a sampled
    obstacle than the distance threshold of the part."""

    obstacle_states: NumPyObstacleStateProvider[ObstacleStatesT]
    sampler: NumPyObstacleStateSampler[ObstacleStatesT, SampledObstacleStatesT]
    distance: NumPyDistanceExtractor[StateT, SampledObstacleStatesT, DistanceT]
    distance_threshold: Float[Array, " V"]
    weight: float
    metric: NumPyRiskMetric[StateT, ObstacleStatesT, SampledObstacleStatesT]

    @staticmethod
    def create[S, OS: ObstacleStates, SOS, D: NumPyDistance](
        *,
        obstacle_states: NumPyObstacleStateProvider[OS],
        sampler: NumPyObstacleStateSampler[OS, SOS],
        distance: NumPyDistanceExtractor[S, SOS, D],
        distance_threshold: Float[Array, " V"],
        weight: float,
        metric: NumPyRiskMetric[S, OS, SOS] | None = None,
    ) -> "NumPyCollisionCost[S, OS, SOS, D]":
        """Creates a collision cost implemented with NumPy.

        The cost of a part of the ego vehicle is the amount by which the distance of
        the part to the nearest obstacle falls below the distance threshold of the
        part. The costs of the parts are summed.

        Args:
            obstacle_states: Provides the predicted obstacle states over the
                planning horizon.
            sampler: Draws samples of the obstacle states from the predicted
                distribution.
            distance: Computes the signed distance between each part of the ego
                vehicle and the nearest sampled obstacle. A negative distance means
                that the part and the obstacle overlap.
            distance_threshold: For each part of the ego vehicle, the distance in
                meters below which the part has a cost.
            weight: The weight of the collision cost.
            metric: Reduces the costs for the samples of the obstacle states to one
                cost for each rollout and time step. When no metric is given, the
                cost is computed for a single sample that `sampler` draws.
        """
        return NumPyCollisionCost(
            obstacle_states=obstacle_states,
            sampler=sampler,
            distance=distance,
            distance_threshold=distance_threshold,
            weight=weight,
            metric=metric
            if metric is not None
            else cast(NumPyRiskMetric[S, OS, SOS], NumPyNoMetric()),
        )

    def __call__(self, *, inputs: ControlInputBatch, states: StateT) -> NumPyCosts:
        def cost(
            *, states: StateT, samples: SampledObstacleStatesT
        ) -> Float[Array, "T M _"]:
            cost = (
                self.distance_threshold[np.newaxis, :, np.newaxis, np.newaxis]
                - self.distance(states=states, obstacle_states=samples).array
            )

            return np.clip(cost, 0, None).sum(axis=1)

        horizon, rollouts = inputs.horizon, inputs.rollout_count

        return NumPySimpleCosts(
            (
                np.zeros((horizon, rollouts))
                if (obstacle_states := self.obstacle_states()).count == 0
                else self.weight
                * self.metric.compute(
                    cost,
                    states=states,
                    obstacle_states=obstacle_states,
                    sampler=self.sampler,
                ).array
            )
        )
