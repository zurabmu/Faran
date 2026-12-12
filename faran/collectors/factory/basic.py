from typing import Final

from faran.collectors.registry import CollectorRegistry
from faran.collectors.retention import EveryStep, LastSteps
from faran.collectors.rollouts import RolloutCollector
from faran.collectors.obstacles import (
    ObstacleStateCollector,
    ObstacleObservationCollector,
    ObstacleForecastCollector,
)
from faran.collectors.risk import RiskCollector
from faran.collectors.samples import SampleCollector
from faran.collectors.state import (
    PlannerStateCollector,
    ModelStateCollector,
    ControlCollector,
    TrajectoryCollector,
)


class collectors:
    class states:
        planner: Final = PlannerStateCollector
        model: Final = ModelStateCollector

    controls: Final = ControlCollector
    trajectories: Final = TrajectoryCollector
    rollouts: Final = RolloutCollector
    samples: Final = SampleCollector
    risk: Final = RiskCollector
    obstacle_states: Final = ObstacleStateCollector
    obstacle_observations: Final = ObstacleObservationCollector
    obstacle_forecasts: Final = ObstacleForecastCollector
    registry: Final = CollectorRegistry.of

    class retention:
        every_step: Final = EveryStep
        last: Final = LastSteps.create
