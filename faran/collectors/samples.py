from dataclasses import dataclass, field

from faran.types import Sampler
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
class SampleCollector[InputSequenceT, InputBatchT](
    Sampler[InputSequenceT, InputBatchT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The sample collector decorates a sampler and collects the control input batch
    of each sampling."""

    inner: Sampler[InputSequenceT, InputBatchT]
    transformer: DataTransformer[InputBatchT]
    _history: History[InputBatchT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[IS, IB](
        sampler: Sampler[IS, IB],
        *,
        transformer: DataTransformer[IB] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "SampleCollector[IS, IB]":
        return SampleCollector(
            sampler, transformer=transformer, _history=History(retention)
        )

    def sample(self, *, around: InputSequenceT) -> InputBatchT:
        self._history.add(samples := self.inner.sample(around=around))
        self.notify()
        return samples

    @property
    def rollout_count(self) -> int:
        return self.inner.rollout_count

    @property
    def key(self) -> str:
        return access.samples.key
