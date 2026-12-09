from dataclasses import dataclass, field

from faran.types import ObstacleStateObserver, ObstacleStateProvider
from faran.collectors.access import access
from faran.collectors.registry import (
    DataTransformer,
    IdentityTransformer,
    ModificationNotifierMixin,
    ListCollectorMixin,
    OnModifyCallback,
)


@dataclass(frozen=True)
class ObstacleStateCollector[ObstacleStatesForTimeStepT](
    ObstacleStateObserver[ObstacleStatesForTimeStepT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The obstacle state collector decorates an obstacle state observer and collects
    the obstacle states of each time step."""

    inner: ObstacleStateObserver[ObstacleStatesForTimeStepT]
    transformer: DataTransformer[ObstacleStatesForTimeStepT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[ObstacleStatesForTimeStepT] = field(default_factory=list)

    @staticmethod
    def decorating[OS](
        observer: ObstacleStateObserver[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
    ) -> "ObstacleStateCollector[OS]":
        return ObstacleStateCollector(observer, transformer=transformer)

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        self._collected.append(states)
        self.inner.observe(states)
        self.notify()

    @property
    def key(self) -> str:
        return access.obstacle_states.key


@dataclass(frozen=True)
class ObstacleObservationCollector[ObstacleStatesForTimeStepT](
    ObstacleStateObserver[ObstacleStatesForTimeStepT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The obstacle observation collector decorates an obstacle state observer and
    collects the observed obstacle states of each time step. When a noisy observer
    passes the states to the decorated observer, the collector collects the noisy
    states."""

    inner: ObstacleStateObserver[ObstacleStatesForTimeStepT]
    transformer: DataTransformer[ObstacleStatesForTimeStepT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[ObstacleStatesForTimeStepT] = field(default_factory=list)

    @staticmethod
    def decorating[OS](
        observer: ObstacleStateObserver[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
    ) -> "ObstacleObservationCollector[OS]":
        return ObstacleObservationCollector(observer, transformer=transformer)

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        self._collected.append(states)
        self.inner.observe(states)
        self.notify()

    @property
    def key(self) -> str:
        return access.obstacle_observations.key


@dataclass(frozen=True)
class ObstacleForecastCollector[ObstacleStatesT](
    ObstacleStateProvider[ObstacleStatesT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The obstacle forecast collector decorates an obstacle state provider and
    collects the predicted obstacle states that the provider returns."""

    inner: ObstacleStateProvider[ObstacleStatesT]
    transformer: DataTransformer[ObstacleStatesT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[ObstacleStatesT] = field(default_factory=list)

    @staticmethod
    def decorating[OS](
        provider: ObstacleStateProvider[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
    ) -> "ObstacleForecastCollector[OS]":
        return ObstacleForecastCollector(provider, transformer=transformer)

    def __call__(self) -> ObstacleStatesT:
        states = self.inner()
        self._collected.append(states)
        self.notify()
        return states

    @property
    def key(self) -> str:
        return access.obstacle_forecasts.key
