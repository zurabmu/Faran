from dataclasses import dataclass, field

from faran.types import (
    Risk,
    RiskMetric,
    ObstacleStateProvider,
    Sampler,
    pytree,
    record,
)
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
class JaxRiskCollector[
    CostFunctionT,
    StateBatchT,
    ObstacleStatesT,
    SamplerT,
    RiskT = Risk,
    RetentionT: Retention = EveryStep,
](
    RiskMetric[CostFunctionT, StateBatchT, ObstacleStatesT, SamplerT, RiskT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The risk collector decorates a risk metric and collects the risk of each
    evaluation of the metric."""

    inner: RiskMetric[CostFunctionT, StateBatchT, ObstacleStatesT, SamplerT, RiskT]
    transformer: DataTransformer[RiskT]
    _history: History[RiskT, RetentionT] = pytree.static_field()
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[CF, SB, OS, S, R, RT: Retention = EveryStep](
        metric: RiskMetric[CF, SB, OS, S, R],
        *,
        transformer: DataTransformer[R] = IdentityTransformer(),
        retention: RT = EveryStep(),
    ) -> "JaxRiskCollector[CF, SB, OS, S, R, RT]":
        return JaxRiskCollector(
            metric, transformer=transformer, _history=History(retention)
        )

    def compute(
        self,
        cost_function: CostFunctionT,
        *,
        states: StateBatchT,
        obstacle_states: ObstacleStatesT,
        sampler: SamplerT,
    ) -> RiskT:
        risk = self.inner.compute(
            cost_function,
            states=states,
            obstacle_states=obstacle_states,
            sampler=sampler,
        )
        record(self, risk)
        return risk

    def receive(self, risk: RiskT, /) -> None:
        self._history.add(risk)
        self.notify()

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def key(self) -> str:
        return access.risks.key


@dataclass(frozen=True)
class JaxObstacleForecastCollector[ObstacleStatesT, RetentionT: Retention = EveryStep](
    ObstacleStateProvider[ObstacleStatesT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The obstacle forecast collector decorates an obstacle state provider and
    collects the predicted obstacle states that the provider returns."""

    inner: ObstacleStateProvider[ObstacleStatesT]
    transformer: DataTransformer[ObstacleStatesT]
    _history: History[ObstacleStatesT, RetentionT] = pytree.static_field()
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[OS, R: Retention = EveryStep](
        provider: ObstacleStateProvider[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
        retention: R = EveryStep(),
    ) -> "JaxObstacleForecastCollector[OS, R]":
        return JaxObstacleForecastCollector(
            provider, transformer=transformer, _history=History(retention)
        )

    def __call__(self) -> ObstacleStatesT:
        states = self.inner()
        record(self, states)
        return states

    def receive(self, states: ObstacleStatesT, /) -> None:
        self._history.add(states)
        self.notify()

    @property
    def key(self) -> str:
        return access.obstacle_forecasts.key


@dataclass(frozen=True)
class JaxSampleCollector[
    InputSequenceT,
    InputBatchT,
    RetentionT: Retention = EveryStep,
](
    Sampler[InputSequenceT, InputBatchT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The sample collector decorates a sampler and collects the control input batch
    of each sampling."""

    inner: Sampler[InputSequenceT, InputBatchT]
    transformer: DataTransformer[InputBatchT]
    _history: History[InputBatchT, RetentionT] = pytree.static_field()
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[IS, IB, R: Retention = EveryStep](
        sampler: Sampler[IS, IB],
        *,
        transformer: DataTransformer[IB] = IdentityTransformer(),
        retention: R = EveryStep(),
    ) -> "JaxSampleCollector[IS, IB, R]":
        return JaxSampleCollector(
            sampler, transformer=transformer, _history=History(retention)
        )

    def sample(self, *, around: InputSequenceT) -> InputBatchT:
        samples = self.inner.sample(around=around)
        record(self, samples)
        return samples

    def receive(self, samples: InputBatchT, /) -> None:
        self._history.add(samples)
        self.notify()

    @property
    def rollout_count(self) -> int:
        return self.inner.rollout_count

    @property
    def key(self) -> str:
        return access.samples.key
