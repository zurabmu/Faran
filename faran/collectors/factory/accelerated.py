from typing import Final

from faran.collectors.registry import CollectorRegistry
from faran.collectors.retention import EveryStep, LastSteps
from faran.collectors.rollouts import RolloutCollector
from faran.collectors.obstacles import (
    ObstacleStateCollector,
    ObstacleObservationCollector,
)
from faran.collectors.state import (
    PlannerStateCollector,
    ModelStateCollector,
    ControlCollector,
    TrajectoryCollector,
)
from faran.collectors.accelerated import (
    JaxRiskCollector,
    JaxObstacleForecastCollector,
    JaxSampleCollector,
)


class collectors:
    class states:
        planner: Final = PlannerStateCollector
        model: Final = ModelStateCollector

    controls: Final = ControlCollector
    trajectories: Final = TrajectoryCollector
    rollouts: Final = RolloutCollector
    samples: Final = JaxSampleCollector
    risk: Final = JaxRiskCollector
    obstacle_states: Final = ObstacleStateCollector
    obstacle_observations: Final = ObstacleObservationCollector
    obstacle_forecasts: Final = JaxObstacleForecastCollector
    registry: Final = CollectorRegistry.of

    class retention:
        every_step: Final = EveryStep
        last: Final = LastSteps.create
