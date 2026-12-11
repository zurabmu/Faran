from typing import Protocol, Self, Any
from dataclasses import dataclass

from faran.types.array import Array, DataType

from jaxtyping import Float


class State(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, " D_x"]:
        """Returns the state as a NumPy array."""
        ...

    @property
    def dimension(self) -> int:
        """Returns the dimension of the state."""
        ...


class StateSequence[StateBatchT = Any](Protocol):
    def step(self, index: int) -> State:
        """Returns the state at time step `index`."""
        ...

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x"]:
        """Returns the state sequence as a NumPy array."""
        ...

    def batched(self) -> StateBatchT:
        """Returns the state sequence as a batch with a single rollout."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the state sequence."""
        ...

    @property
    def dimension(self) -> int:
        """State dimension."""
        ...


class StateBatch(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x M"]:
        """Returns the states as a NumPy array."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the state batch."""
        ...

    @property
    def dimension(self) -> int:
        """State dimension."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts in the batch."""
        ...


class ControlInputSequence(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_u"]:
        """Returns the control input sequence as a NumPy array."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the control input sequence."""
        ...

    @property
    def dimension(self) -> int:
        """Control input dimension."""
        ...


class ControlInputBatch(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_u M"]:
        """Returns the control inputs as a NumPy array."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the control input batch."""
        ...

    @property
    def dimension(self) -> int:
        """Control input dimension."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts in the batch."""
        ...


class DynamicalModel[StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT](
    Protocol
):
    def simulate(self, inputs: InputBatchT, initial_state: StateT) -> StateBatchT:
        """Simulates the dynamical model for each rollout of `inputs`, starting from
        `initial_state`."""
        ...

    def step(self, inputs: InputSequenceT, state: StateT) -> StateT:
        """Simulates one time step of the dynamical model from `state`, with the first control
        input of `inputs`."""
        ...

    def forward(self, inputs: InputSequenceT, state: StateT) -> StateSequenceT:
        """Simulates the dynamical model with the control input sequence `inputs`, starting from
        `state`."""
        ...


class Costs(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T M"]:
        """Returns the costs as a NumPy array."""
        ...

    def zero(self) -> Self:
        """Returns costs of the same type and shape, with every cost set to zero."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the costs."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts the costs correspond to."""
        ...


class CostFunction[InputBatchT, StateBatchT, CostsT](Protocol):
    def __call__(self, *, inputs: InputBatchT, states: StateBatchT) -> CostsT:
        """Computes the cost for each time step and rollout."""
        ...


class Sampler[InputSequenceT, InputBatchT](Protocol):
    def sample(self, *, around: InputSequenceT) -> InputBatchT:
        """Samples a batch of control input sequences around the nominal control input sequence
        `around`."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts the sampler generates."""
        ...


class Weights(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, " M"]:
        """Returns the weights as a NumPy array."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts the weights correspond to."""
        ...


@dataclass(kw_only=True, frozen=True)
class DebugData[WeightsT]:
    """Data for inspecting a planner step.

    Attributes:
        trajectory_weights: Softmax weight of each rollout.
    """

    trajectory_weights: WeightsT


@dataclass(frozen=True)
class Control[InputSequenceT, WeightsT]:
    """Control input sequences that a planner step returns.

    Attributes:
        optimal: Weighted average of the sampled control input sequences, after filtering.
        nominal: Control input sequence that the next planner step samples around.
        debug: Data for inspecting the planner step.
    """

    optimal: InputSequenceT
    nominal: InputSequenceT
    debug: DebugData[WeightsT]


class PlannerControl[InputSequenceT](Protocol):
    """The control input sequences that a planner step returns."""

    @property
    def optimal(self) -> InputSequenceT:
        """The control input sequence that the planner step computed."""
        ...

    @property
    def nominal(self) -> InputSequenceT:
        """The control input sequence that the next planner step starts from."""
        ...


class Planner[StateT, InputSequenceT, ControlT](Protocol):
    """A planner that computes control input sequences, one planner step at a time."""

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> ControlT:
        """Computes the optimal control input sequence from `nominal_input` and
        `initial_state`, and the nominal control input sequence of the next planner
        step."""
        ...


class Mppi[StateT, InputSequenceT, WeightsT = Any](
    Planner[StateT, InputSequenceT, Control[InputSequenceT, WeightsT]], Protocol
):
    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> Control[InputSequenceT, WeightsT]:
        """Runs one iteration of the MPPI algorithm to compute the next optimal and nominal
        control input sequences.
        """
        ...


class UpdateFunction[InputSequenceT](Protocol):
    def __call__(
        self, *, nominal_input: InputSequenceT, optimal_input: InputSequenceT
    ) -> InputSequenceT:
        """Returns the nominal control input sequence for the next planner step, computed from
        the optimal control input sequence.
        """
        ...


class PaddingFunction[NominalT, PaddingT](Protocol):
    def __call__(self, *, nominal_input: NominalT, padding_size: int) -> PaddingT:
        """Returns `padding_size` time steps of control inputs, which are appended to the
        shifted nominal control input sequence."""
        ...


class FilterFunction[InputSequenceT](Protocol):
    def __call__(self, *, optimal_input: InputSequenceT) -> InputSequenceT:
        """Filters the optimal control input sequence."""
        ...


class TemperatureProvider(Protocol):
    def __call__(self) -> float:
        """Returns the temperature for the next planner step. The temperature is
        positive."""
        ...
