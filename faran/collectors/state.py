from typing import Any
from dataclasses import dataclass, field

from faran.types import (
    State,
    StateSequence,
    ControlInputSequence,
    Weights,
    DynamicalModel,
    Control,
    Mppi,
    StateTrajectories,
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
class StateCollector[
    StateT = State,
    InputSequenceT = Any,
    WeightsT = Any,
    RetentionT: Retention = EveryStep,
](
    Mppi[StateT, InputSequenceT, WeightsT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The state collector decorates an MPPI planner and collects the initial state of
    each planning step."""

    inner: Mppi[StateT, InputSequenceT, WeightsT]
    transformer: DataTransformer[StateT, Any]
    _history: History[StateT, RetentionT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S: State, IS, W, R: Retention = EveryStep](
        mppi: Mppi[S, IS, W],
        *,
        transformer: DataTransformer[S, Any] = IdentityTransformer(),
        retention: R = EveryStep(),
    ) -> "StateCollector[S, IS, W, R]":
        return StateCollector(
            mppi, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        temperature: float,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
        self._history.add(initial_state)
        self.notify()

        return self.inner.step(
            temperature=temperature,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

    @property
    def key(self) -> str:
        return access.states.key


@dataclass(frozen=True)
class ControlCollector[
    StateT = Any,
    InputSequenceT = ControlInputSequence,
    WeightsT = Weights,
    RetentionT: Retention = EveryStep,
](
    Mppi[StateT, InputSequenceT, WeightsT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The control collector decorates an MPPI planner and collects the control that
    each planning step returns."""

    inner: Mppi[StateT, InputSequenceT, WeightsT]
    transformer: DataTransformer[Control[InputSequenceT, WeightsT]]
    _history: History[Control[InputSequenceT, WeightsT], RetentionT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, IS, W, R: Retention = EveryStep](
        mppi: Mppi[S, IS, W],
        *,
        transformer: DataTransformer[Control[IS, W]] = IdentityTransformer(),
        retention: R = EveryStep(),
    ) -> "ControlCollector[S, IS, W, R]":
        return ControlCollector(
            mppi, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        temperature: float,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
        self._history.add(
            control := self.inner.step(
                temperature=temperature,
                nominal_input=nominal_input,
                initial_state=initial_state,
            )
        )
        self.notify()
        return control

    @property
    def key(self) -> str:
        return access.controls.key


@dataclass(frozen=True)
class TrajectoryCollector[
    StateT = Any,
    TrajectoriesT = StateSequence,
    InputSequenceT = Any,
    WeightsT = Any,
    RetentionT: Retention = EveryStep,
](
    Mppi[StateT, InputSequenceT, WeightsT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The trajectory collector decorates an MPPI planner and collects the optimal and
    nominal trajectories of each planning step."""

    inner: Mppi[StateT, InputSequenceT, WeightsT]
    model: DynamicalModel[StateT, TrajectoriesT, Any, InputSequenceT, Any]
    transformer: DataTransformer[StateTrajectories[TrajectoriesT]]
    _history: History[StateTrajectories[TrajectoriesT], RetentionT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, SS, IS, W, R: Retention = EveryStep](
        mppi: Mppi[S, IS, W],
        *,
        model: DynamicalModel[S, SS, Any, IS, Any],
        transformer: DataTransformer[StateTrajectories[SS]] = IdentityTransformer(),
        retention: R = EveryStep(),
    ) -> "TrajectoryCollector[S, SS, IS, W, R]":
        return TrajectoryCollector(
            mppi, model=model, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        temperature: float,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
        control = self.inner.step(
            temperature=temperature,
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

        self._history.add_lazy(
            lambda: self._trajectories(control, initial_state=initial_state)
        )
        self.notify()

        return control

    @property
    def key(self) -> str:
        return access.trajectories.key

    def _trajectories(
        self, control: Control[InputSequenceT, WeightsT], *, initial_state: StateT
    ) -> StateTrajectories[TrajectoriesT]:
        return StateTrajectories(
            optimal=self.model.forward(control.optimal, state=initial_state),
            nominal=self.model.forward(control.nominal, state=initial_state),
        )
