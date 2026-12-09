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
    ListCollectorMixin,
    OnModifyCallback,
)


@dataclass(frozen=True)
class JaxRiskCollector[
    CostFunctionT,
    StateBatchT,
    ObstacleStatesT,
    SamplerT,
    RiskT = Risk,
](
    RiskMetric[CostFunctionT, StateBatchT, ObstacleStatesT, SamplerT, RiskT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The risk collector decorates a risk metric and collects the risk of each
    evaluation of the metric. Risks are also collected when the metric is evaluated
    inside a JIT compiled function."""

    inner: RiskMetric[CostFunctionT, StateBatchT, ObstacleStatesT, SamplerT, RiskT]
    transformer: DataTransformer[RiskT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[RiskT] = pytree.static_field(default_factory=list)

    @staticmethod
    def decorating[CF, SB, OS, S, R](
        metric: RiskMetric[CF, SB, OS, S, R],
        *,
        transformer: DataTransformer[R] = IdentityTransformer(),
    ) -> "JaxRiskCollector[CF, SB, OS, S, R]":
        return JaxRiskCollector(metric, transformer=transformer)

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
        self._collected.append(risk)
        self.notify()

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def key(self) -> str:
        return access.risks.key


@dataclass(frozen=True)
class JaxObstacleForecastCollector[ObstacleStatesT](
    ObstacleStateProvider[ObstacleStatesT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The obstacle forecast collector decorates an obstacle state provider and
    collects the predicted obstacle states that the provider returns. Predicted states
    are also collected when the provider is called inside a JIT compiled function."""

    inner: ObstacleStateProvider[ObstacleStatesT]
    transformer: DataTransformer[ObstacleStatesT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[ObstacleStatesT] = pytree.static_field(default_factory=list)

    @staticmethod
    def decorating[OS](
        provider: ObstacleStateProvider[OS],
        *,
        transformer: DataTransformer[OS] = IdentityTransformer(),
    ) -> "JaxObstacleForecastCollector[OS]":
        return JaxObstacleForecastCollector(provider, transformer=transformer)

    def __call__(self) -> ObstacleStatesT:
        states = self.inner()
        record(self, states)
        return states

    def receive(self, states: ObstacleStatesT, /) -> None:
        self._collected.append(states)
        self.notify()

    @property
    def key(self) -> str:
        return access.obstacle_forecasts.key


@dataclass(frozen=True)
class JaxSampleCollector[InputSequenceT, InputBatchT](
    Sampler[InputSequenceT, InputBatchT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The sample collector decorates a sampler and collects the control input batch
    of each sampling. Control input batches are also collected when the sampler is
    called inside a JIT compiled function."""

    inner: Sampler[InputSequenceT, InputBatchT]
    transformer: DataTransformer[InputBatchT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[InputBatchT] = pytree.static_field(default_factory=list)

    @staticmethod
    def decorating[IS, IB](
        sampler: Sampler[IS, IB],
        *,
        transformer: DataTransformer[IB] = IdentityTransformer(),
    ) -> "JaxSampleCollector[IS, IB]":
        return JaxSampleCollector(sampler, transformer=transformer)

    def sample(self, *, around: InputSequenceT) -> InputBatchT:
        samples = self.inner.sample(around=around)
        record(self, samples)
        return samples

    def receive(self, samples: InputBatchT, /) -> None:
        self._collected.append(samples)
        self.notify()

    @property
    def rollout_count(self) -> int:
        return self.inner.rollout_count

    @property
    def key(self) -> str:
        return access.samples.key
