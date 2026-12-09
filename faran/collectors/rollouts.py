from typing import Any, Callable, Protocol, Sequence
from dataclasses import dataclass, field
from functools import cached_property

from faran.types import Control, DynamicalModel, Mppi
from faran.collectors.access import access
from faran.collectors.registry import (
    DataTransformer,
    IdentityTransformer,
    ModificationNotifierMixin,
    OnModifyCallback,
)


class CollectedSamples[InputBatchT](Protocol):
    def collected(self, *, take: int) -> Sequence[InputBatchT]:
        """Returns the first `take` control input batches."""
        ...


def unchanged[S](state: S, /) -> S:
    return state


@dataclass(frozen=True)
class RolloutCollector[
    PlannerStateT,
    StateT,
    StateBatchT,
    InputBatchT,
    InputSequenceT = Any,
    WeightsT = Any,
](Mppi[PlannerStateT, InputSequenceT, WeightsT], ModificationNotifierMixin):
    """The rollout collector decorates an MPPI planner and collects the rollouts of
    each planning step. The rollouts are simulated from the collected samples when the
    rollouts are first read."""

    @dataclass(frozen=True)
    class LazyRollouts[T]:
        factory: Callable[[], T]

        @cached_property
        def value(self) -> T:
            return self.factory()

    inner: Mppi[PlannerStateT, InputSequenceT, WeightsT]
    model: DynamicalModel[StateT, Any, StateBatchT, Any, InputBatchT]
    samples: CollectedSamples[InputBatchT]
    model_state: Callable[[PlannerStateT], StateT]
    transformer: DataTransformer[StateBatchT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)
    _collected: list[LazyRollouts[StateBatchT]] = field(default_factory=list)

    @staticmethod
    def decorating[PS, S, SB, IB, IS, W](
        mppi: Mppi[PS, IS, W],
        *,
        model: DynamicalModel[S, Any, SB, Any, IB],
        samples: CollectedSamples[IB],
        model_state: Callable[[PS], S] = unchanged,
        transformer: DataTransformer[SB] = IdentityTransformer(),
    ) -> "RolloutCollector[PS, S, SB, IB, IS, W]":
        """Creates a rollout collector for `mppi`.

        Args:
            samples: Collector of the samples that `mppi` draws in each step.
            model_state: Converts the state that `mppi` plans from into a state of
                `model`, such as the physical part of an augmented state.
        """
        return RolloutCollector(
            mppi,
            model=model,
            samples=samples,
            model_state=model_state,
            transformer=transformer,
        )

    def step(
        self,
        *,
        temperature: float,
        nominal_input: InputSequenceT,
        initial_state: PlannerStateT,
    ) -> Control[InputSequenceT, WeightsT]:
        control = self.inner.step(
            temperature=temperature,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        self._collected.append(
            self._lazy_rollouts(step=len(self._collected), initial_state=initial_state)
        )
        self.notify()

        return control

    def collected(self, *, take: int) -> Sequence[StateBatchT]:
        return [it.value for it in self._collected[:take]]

    @property
    def key(self) -> str:
        return access.rollouts.key

    @property
    def count(self) -> int:
        return len(self._collected)

    def _lazy_rollouts(
        self, *, step: int, initial_state: PlannerStateT
    ) -> LazyRollouts[StateBatchT]:
        def rollouts() -> StateBatchT:
            return self.model.simulate(
                inputs=self.samples.collected(take=step + 1)[step],
                initial_state=self.model_state(initial_state),
            )

        return self.LazyRollouts(rollouts)
