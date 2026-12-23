from typing import Any
from dataclasses import dataclass, field

from faran.types import (
    State,
    StateSequence,
    DynamicalModel,
    Planner,
    PlannerControl,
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
class PlannerStateCollector[StateT = State, InputSequenceT = Any, ControlT = Any](
    Planner[StateT, InputSequenceT, ControlT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The planner state collector decorates a planner and collects the initial
    state of each planning step."""

    inner: Planner[StateT, InputSequenceT, ControlT]
    transformer: DataTransformer[StateT, Any]
    _history: History[StateT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S: State, IS, C](
        planner: Planner[S, IS, C],
        *,
        transformer: DataTransformer[S, Any] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "PlannerStateCollector[S, IS, C]":
        return PlannerStateCollector(
            planner, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> ControlT:
        self._history.add(initial_state)
        self.notify()

        return self.inner.step(
            nominal_input=nominal_input,
            initial_state=initial_state,
        )

    @property
    def key(self) -> str:
        return access.states.key


@dataclass(frozen=True)
class ModelStateCollector[
    StateT = State,
    StateSequenceT = Any,
    StateBatchT = Any,
    InputSequenceT = Any,
    InputBatchT = Any,
](
    DynamicalModel[StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The model state collector decorates a dynamical model and collects the state
    that each step of the model starts from."""

    inner: DynamicalModel[
        StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
    ]
    transformer: DataTransformer[StateT, Any]
    _history: History[StateT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, SS, SB, IS, IB](
        model: DynamicalModel[S, SS, SB, IS, IB],
        *,
        transformer: DataTransformer[S, Any] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ModelStateCollector[S, SS, SB, IS, IB]":
        return ModelStateCollector(
            model, transformer=transformer, _history=History(retention)
        )

    def simulate(self, inputs: InputBatchT, initial_state: StateT) -> StateBatchT:
        return self.inner.simulate(inputs, initial_state)

    def step(self, inputs: InputSequenceT, state: StateT) -> StateT:
        self._history.add(state)
        self.notify()

        return self.inner.step(inputs, state)

    def forward(self, inputs: InputSequenceT, state: StateT) -> StateSequenceT:
        return self.inner.forward(inputs, state)

    @property
    def key(self) -> str:
        return access.states.key


@dataclass(frozen=True)
class ControlCollector[StateT = Any, InputSequenceT = Any, ControlT = Any](
    Planner[StateT, InputSequenceT, ControlT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The control collector decorates a planner and collects the control that each
    planning step returns."""

    inner: Planner[StateT, InputSequenceT, ControlT]
    transformer: DataTransformer[ControlT]
    _history: History[ControlT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, IS, C](
        planner: Planner[S, IS, C],
        *,
        transformer: DataTransformer[C] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ControlCollector[S, IS, C]":
        return ControlCollector(
            planner, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> ControlT:
        self._history.add(
            control := self.inner.step(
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
    ControlT: PlannerControl = Any,
](
    Planner[StateT, InputSequenceT, ControlT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The trajectory collector decorates a planner and collects the optimal and
    nominal trajectories of each planning step."""

    inner: Planner[StateT, InputSequenceT, ControlT]
    model: DynamicalModel[StateT, TrajectoriesT, Any, InputSequenceT, Any]
    transformer: DataTransformer[StateTrajectories[TrajectoriesT]]
    _history: History[StateTrajectories[TrajectoriesT]]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, SS, IS, C: PlannerControl](
        planner: Planner[S, IS, C],
        *,
        model: DynamicalModel[S, SS, Any, IS, Any],
        transformer: DataTransformer[StateTrajectories[SS]] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "TrajectoryCollector[S, SS, IS, C]":
        return TrajectoryCollector(
            planner, model=model, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> ControlT:
        control = self.inner.step(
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
        self, control: ControlT, *, initial_state: StateT
    ) -> StateTrajectories[TrajectoriesT]:
        return StateTrajectories(
            optimal=self.model.forward(control.optimal, state=initial_state),
            nominal=self.model.forward(control.nominal, state=initial_state),
        )
