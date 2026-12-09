from dataclasses import dataclass, field

from faran.types import Sampler
from faran.collectors.access import access
from faran.collectors.registry import (
    DataTransformer,
    IdentityTransformer,
    ModificationNotifierMixin,
    ListCollectorMixin,
    OnModifyCallback,
)


@dataclass(frozen=True)
class SampleCollector[InputSequenceT, InputBatchT](
    Sampler[InputSequenceT, InputBatchT],
    ModificationNotifierMixin,
    ListCollectorMixin,
):
    """The sample collector decorates a sampler and collects the control input batch
    of each sampling."""

    inner: Sampler[InputSequenceT, InputBatchT]
    transformer: DataTransformer[InputBatchT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[InputBatchT] = field(default_factory=list)

    @staticmethod
    def decorating[IS, IB](
        sampler: Sampler[IS, IB],
        *,
        transformer: DataTransformer[IB] = IdentityTransformer(),
    ) -> "SampleCollector[IS, IB]":
        return SampleCollector(sampler, transformer=transformer)

    def sample(self, *, around: InputSequenceT) -> InputBatchT:
        self._collected.append(samples := self.inner.sample(around=around))
        self.notify()
        return samples

    @property
    def rollout_count(self) -> int:
        return self.inner.rollout_count

    @property
    def key(self) -> str:
        return access.samples.key
