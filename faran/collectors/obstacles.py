from dataclasses import dataclass, field

from faran.types import ObstacleStateObserver, ObstacleStateProvider
from faran.collectors.access import access
from faran.collectors.registry import (
    DataTransformer,
    IdentityTransformer,
    ModificationNotifierMixin,
    OnModifyCallback,
)
from faran.collectors.retention import Retention, EveryStep
from faran.collectors.history import History, HistoryMixin


@dataclass(frozen=True)
class ObstacleStateCollector[ObstacleStatesForTimeStepT](
    ObstacleStateObserver[ObstacleStatesForTimeStepT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The obstacle state collector decorates an obstacle state observer and collects
    the obstacle states of each time step."""

    inner: ObstacleStateObserver[ObstacleStatesForTimeStepT]
    transformer: DataTransformer[ObstacleStatesForTimeStepT]
    _history: History[ObstacleStatesForTimeStepT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[OS](
        observer: ObstacleStateObserver[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ObstacleStateCollector[OS]":
        return ObstacleStateCollector(
            observer, transformer=transformer, _history=History(retention)
        )

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        self._history.add(states)
        self.inner.observe(states)
        self.notify()

    @property
    def key(self) -> str:
        return access.obstacle_states.key


@dataclass(frozen=True)
class ObstacleObservationCollector[ObstacleStatesForTimeStepT](
    ObstacleStateObserver[ObstacleStatesForTimeStepT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The obstacle observation collector decorates an obstacle state observer and
    collects the observed obstacle states of each time step."""

    inner: ObstacleStateObserver[ObstacleStatesForTimeStepT]
    transformer: DataTransformer[ObstacleStatesForTimeStepT]
    _history: History[ObstacleStatesForTimeStepT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[OS](
        observer: ObstacleStateObserver[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ObstacleObservationCollector[OS]":
        return ObstacleObservationCollector(
            observer, transformer=transformer, _history=History(retention)
        )

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        self._history.add(states)
        self.inner.observe(states)
        self.notify()

    @property
    def key(self) -> str:
        return access.obstacle_observations.key


@dataclass(frozen=True)
class ObstacleForecastCollector[ObstacleStatesT](
    ObstacleStateProvider[ObstacleStatesT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The obstacle forecast collector decorates an obstacle state provider and
    collects the predicted obstacle states that the provider returns."""

    inner: ObstacleStateProvider[ObstacleStatesT]
    transformer: DataTransformer[ObstacleStatesT]
    _history: History[ObstacleStatesT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[OS](
        provider: ObstacleStateProvider[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ObstacleForecastCollector[OS]":
        return ObstacleForecastCollector(
            provider, transformer=transformer, _history=History(retention)
        )

    def __call__(self) -> ObstacleStatesT:
        states = self.inner()
        self._history.add(states)
        self.notify()
        return states

    @property
    def key(self) -> str:
        return access.obstacle_forecasts.key
