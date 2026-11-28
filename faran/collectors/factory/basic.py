from typing import Final

from faran.collectors.registry import CollectorRegistry
from faran.collectors.obstacles import (
    ObstacleStateCollector,
    ObstacleObservationCollector,
    ObstacleForecastCollector,
)
from faran.collectors.risk import RiskCollector
from faran.collectors.samples import SampleCollector
from faran.collectors.state import (
    StateCollector,
    ControlCollector,
    TrajectoryCollector,
)


class collectors:
    states: Final = StateCollector
    controls: Final = ControlCollector
    trajectories: Final = TrajectoryCollector
    samples: Final = SampleCollector
    risk: Final = RiskCollector
    obstacle_states: Final = ObstacleStateCollector
    obstacle_observations: Final = ObstacleObservationCollector
    obstacle_forecasts: Final = ObstacleForecastCollector
    registry: Final = CollectorRegistry.of
