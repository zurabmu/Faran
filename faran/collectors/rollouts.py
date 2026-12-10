from typing import Any, Callable, Protocol, Sequence
from dataclasses import dataclass, field

from faran.types import Control, DynamicalModel, Mppi
from faran.collectors.access import access
from faran.collectors.registry import (
    DataTransformer,
    IdentityTransformer,
    ModificationNotifierMixin,
    OnModifyCallback,
)
from faran.collectors.retention import EveryStep
from faran.collectors.history import History, HistoryMixin


class CollectedSamples[InputBatchT](Protocol):
    def head(self, *, steps: int) -> Sequence[InputBatchT]:
        """Returns the control input batches of the first `steps` steps."""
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
    _history: History[StateBatchT, EveryStep]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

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
            _history=History(EveryStep()),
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

        step = self._history.count
        self._history.add_lazy(
            lambda: self._rollouts(step=step, initial_state=initial_state)
        )
        self.notify()

        return control

    @property
    def key(self) -> str:
        return access.rollouts.key

    def _rollouts(self, *, step: int, initial_state: PlannerStateT) -> StateBatchT:
        return self.model.simulate(
            inputs=self.samples.head(steps=step + 1)[step],
            initial_state=self.model_state(initial_state),
        )
