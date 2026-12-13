from dataclasses import dataclass
from typing import Final

from faran.numpy import types


@dataclass(frozen=True)
class NavigationConfig:
    time: types.Time
    step_interval: float
    horizon: int
    rollout_count: int
    rollouts_drawn: int
    temperature: float
    speed_limits: tuple[float, float]
    turn_rate_limits: tuple[float, float]
    noise: tuple[float, float]
    goal_weight: float
    terminal_weight: float
    obstacle_weight: float
    obstacle_margin: float
    speed_weight: float
    arrival_distance: float
    step_limit: int
    trail_lifetime: int
    taken_color: str
    plan_color: str
    rollout_color: str
    obstacle_color: str


NAVIGATION_CONFIG: Final = NavigationConfig(
    time=types.time(step_size=0.05),
    step_interval=0.045,
    horizon=60,
    rollout_count=128,
    rollouts_drawn=64,
    temperature=0.5,
    speed_limits=(0.0, 2.4),
    turn_rate_limits=(-2.6, 2.6),
    noise=(0.45, 0.8),
    goal_weight=0.6,
    terminal_weight=12.0,
    obstacle_weight=400.0,
    obstacle_margin=0.25,
    speed_weight=0.4,
    arrival_distance=0.3,
    step_limit=600,
    trail_lifetime=66,
    taken_color="#ffa487",
    plan_color="#a3a6ff",
    rollout_color="#a3a6ff12",
    obstacle_color="#3e3650",
)
