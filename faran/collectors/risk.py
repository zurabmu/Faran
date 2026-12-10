from dataclasses import dataclass, field

from faran.types import Risk, RiskMetric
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
class RiskCollector[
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
    _history: History[RiskT, RetentionT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[CF, SB, OS, S, R, RT: Retention = EveryStep](
        metric: RiskMetric[CF, SB, OS, S, R],
        *,
        transformer: DataTransformer[R] = IdentityTransformer(),
        retention: RT = EveryStep(),
    ) -> "RiskCollector[CF, SB, OS, S, R, RT]":
        return RiskCollector(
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
        self._history.add(
            risk := self.inner.compute(
                cost_function,
                states=states,
                obstacle_states=obstacle_states,
                sampler=sampler,
            )
        )
        self.notify()
        return risk

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def key(self) -> str:
        return access.risks.key
