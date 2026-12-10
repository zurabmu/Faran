from typing import Any, Callable, Protocol
from dataclasses import dataclass, field

from faran.types import Control, DynamicalModel, Mppi
from faran.collectors.access import access
from faran.collectors.registry import (
    DataTransformer,
    IdentityTransformer,
    ModificationNotifierMixin,
    OnModifyCallback,
)
from faran.collectors.retention import Retention, EveryStep
from faran.collectors.history import History, HistoryMixin


class CollectedSamples[InputBatchT](Protocol):
    def latest(self) -> InputBatchT:
        """Returns the control input batch of the last step."""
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
    RetentionT: Retention = EveryStep,
](
    Mppi[PlannerStateT, InputSequenceT, WeightsT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The rollout collector decorates an MPPI planner and collects the rollouts of
    each planning step."""

    inner: Mppi[PlannerStateT, InputSequenceT, WeightsT]
    model: DynamicalModel[StateT, Any, StateBatchT, Any, InputBatchT]
    samples: CollectedSamples[InputBatchT]
    model_state: Callable[[PlannerStateT], StateT]
    transformer: DataTransformer[StateBatchT]
    _history: History[StateBatchT, RetentionT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[PS, S, SB, IB, IS, W, R: Retention = EveryStep](
        mppi: Mppi[PS, IS, W],
        *,
        model: DynamicalModel[S, Any, SB, Any, IB],
        samples: CollectedSamples[IB],
        model_state: Callable[[PS], S] = unchanged,
        transformer: DataTransformer[SB] = IdentityTransformer(),
        retention: R = EveryStep(),
    ) -> "RolloutCollector[PS, S, SB, IB, IS, W, R]":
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
            _history=History(retention),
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

        samples = self.samples.latest()
        self._history.add_lazy(
            lambda: self._rollouts(samples, initial_state=initial_state)
        )
        self.notify()

        return control

    @property
    def key(self) -> str:
        return access.rollouts.key

    def _rollouts(
        self, samples: InputBatchT, *, initial_state: PlannerStateT
    ) -> StateBatchT:
        return self.model.simulate(
            inputs=samples, initial_state=self.model_state(initial_state)
        )
