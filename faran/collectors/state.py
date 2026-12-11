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
class StateCollector[StateT = State, InputSequenceT = Any, WeightsT = Any](
    Mppi[StateT, InputSequenceT, WeightsT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The state collector decorates an MPPI planner and collects the initial state of
    each planning step."""

    inner: Mppi[StateT, InputSequenceT, WeightsT]
    transformer: DataTransformer[StateT, Any]
    _history: History[StateT]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S: State, IS, W](
        mppi: Mppi[S, IS, W],
        *,
        transformer: DataTransformer[S, Any] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "StateCollector[S, IS, W]":
        return StateCollector(
            mppi, transformer=transformer, _history=History(retention)
        )

    @staticmethod
    def decorating_model[S, SS, SB, IS, IB](
        model: DynamicalModel[S, SS, SB, IS, IB],
        *,
        transformer: DataTransformer[S, Any] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ModelStateCollector[S, SS, SB, IS, IB]":
        """Creates a `ModelStateCollector` that decorates `model`."""
        return ModelStateCollector(
            model, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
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
class ControlCollector[
    StateT = Any,
    InputSequenceT = ControlInputSequence,
    WeightsT = Weights,
](
    Mppi[StateT, InputSequenceT, WeightsT],
    ModificationNotifierMixin,
    HistoryMixin,
):
    """The control collector decorates an MPPI planner and collects the control that
    each planning step returns."""

    inner: Mppi[StateT, InputSequenceT, WeightsT]
    transformer: DataTransformer[Control[InputSequenceT, WeightsT]]
    _history: History[Control[InputSequenceT, WeightsT]]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, IS, W](
        mppi: Mppi[S, IS, W],
        *,
        transformer: DataTransformer[Control[IS, W]] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "ControlCollector[S, IS, W]":
        return ControlCollector(
            mppi, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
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
    WeightsT = Any,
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
    _history: History[StateTrajectories[TrajectoriesT]]
    _callbacks: list[OnModifyCallback] = field(default_factory=list)

    @staticmethod
    def decorating[S, SS, IS, W](
        mppi: Mppi[S, IS, W],
        *,
        model: DynamicalModel[S, SS, Any, IS, Any],
        transformer: DataTransformer[StateTrajectories[SS]] = IdentityTransformer(),
        retention: Retention = EveryStep(),
    ) -> "TrajectoryCollector[S, SS, IS, W]":
        return TrajectoryCollector(
            mppi, model=model, transformer=transformer, _history=History(retention)
        )

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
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
        self, control: Control[InputSequenceT, WeightsT], *, initial_state: StateT
    ) -> StateTrajectories[TrajectoriesT]:
        return StateTrajectories(
            optimal=self.model.forward(control.optimal, state=initial_state),
            nominal=self.model.forward(control.nominal, state=initial_state),
        )
