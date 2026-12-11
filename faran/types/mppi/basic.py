from typing import Protocol, Self, Any

from faran.types.array import Array
from faran.types.mppi.common import (
    State,
    StateSequence,
    StateBatch,
    ControlInputSequence,
    ControlInputBatch,
    DynamicalModel,
    Costs,
    CostFunction,
    Sampler,
    UpdateFunction,
    PaddingFunction,
    FilterFunction,
)

from jaxtyping import Float


class NumPyState(State, Protocol):
    @property
    def array(self) -> Float[Array, " D_x"]:
        """Returns the underlying NumPy array representing the state."""
        ...


class NumPyStateSequence[StateBatchT = Any](StateSequence[StateBatchT], Protocol):
    def step(self, index: int) -> NumPyState:
        """Returns the state at time step `index`."""
        ...

    @property
    def array(self) -> Float[Array, "T D_x"]:
        """Returns the underlying NumPy array representing the state sequence."""
        ...


class NumPyStateBatch(StateBatch, Protocol):
    @property
    def array(self) -> Float[Array, "T D_x M"]:
        """Returns the underlying NumPy array representing the state batch."""
        ...


class NumPyControlInputSequence(ControlInputSequence, Protocol):
    def similar(self, *, array: Float[Array, "T D_u"]) -> Self:
        """Creates a control input sequence of the same type, with `array` as the data."""
        ...

    @property
    def array(self) -> Float[Array, "T D_u"]:
        """Returns the underlying NumPy array representing the control input sequence."""
        ...


class NumPyControlInputBatch(ControlInputBatch, Protocol):
    @property
    def array(self) -> Float[Array, "T D_u M"]:
        """Returns the underlying NumPy array representing the control input batch."""
        ...


class NumPyCosts(Costs, Protocol):
    def similar(self, *, array: Float[Array, "T M"]) -> Self:
        """Creates costs of the same type, with `array` as the data."""
        ...

    @property
    def array(self) -> Float[Array, "T M"]:
        """Returns the underlying NumPy array representing the costs."""
        ...


class NumPyDynamicalModel[
    StateT,
    StateSequenceT,
    StateBatchT,
    InputSequenceT,
    InputBatchT,
](
    DynamicalModel[StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT],
    Protocol,
): ...


class NumPyTransition[StateBatchT, InputBatchT](Protocol):
    def __call__(
        self,
        *,
        inputs: InputBatchT,
        states: StateBatchT,
        time_step: int,
    ) -> StateBatchT:
        """Returns the state of each rollout after time step `time_step` of the
        horizon. `states` holds the state of each rollout before the time step, and
        `inputs` holds the control input of each rollout. Both batches have a horizon
        of one time step."""
        ...


class NumPyTransitionModel[StateBatchT, InputBatchT](Protocol):
    def transition(self, *, horizon: int) -> NumPyTransition[StateBatchT, InputBatchT]:
        """Returns the transition of the model for a horizon of `horizon` time steps.
        Fails when a part of the model that changes over time, such as the motion of a
        moving mount, covers fewer time steps."""
        ...


class NumPyStateBatchCreator[StateBatchT](Protocol):
    def __call__(self, *, array: Float[Array, "T D_x M"]) -> StateBatchT:
        """Creates a state batch from the given array."""
        ...


class NumPySampler[InputSequenceT, InputBatchT](
    Sampler[InputSequenceT, InputBatchT], Protocol
): ...


class NumPyCostFunction[InputBatchT, StateBatchT, CostsT](
    CostFunction[InputBatchT, StateBatchT, CostsT], Protocol
): ...


class NumPyUpdateFunction[InputSequenceT](UpdateFunction[InputSequenceT], Protocol): ...


class NumPyPaddingFunction[NominalT, PaddingT](
    PaddingFunction[NominalT, PaddingT], Protocol
): ...


class NumPyFilterFunction[InputSequenceT](FilterFunction[InputSequenceT], Protocol): ...
