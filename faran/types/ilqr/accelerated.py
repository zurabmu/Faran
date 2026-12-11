from typing import Protocol, Self
from dataclasses import dataclass

from faran.types.pytrees import pytree
from faran.types.mppi import Planner

from jaxtyping import Array as JaxArray, Bool, Float, Int


@pytree
@dataclass(frozen=True)
class IlqrDebugData:
    """Data for inspecting an iLQR planner step.

    Attributes:
        costs: The cost of each time step. Row 0 holds the costs of the nominal states
            and inputs, and row i holds the costs after iteration i.
    """

    costs: Float[JaxArray, "I T"]


@pytree
@dataclass(frozen=True)
class IlqrControl[InputSequenceT]:
    """The control input sequences that an iLQR planner step returns.

    Attributes:
        optimal: The control input sequence after the last iteration.
        nominal: The control input sequence that the next planner step starts from.
        debug: Data for inspecting the planner step.
    """

    optimal: InputSequenceT
    nominal: InputSequenceT
    debug: IlqrDebugData


@pytree
@dataclass(frozen=True)
class IlqrDerivatives:
    """The first and second derivatives of the transitions and the cost along a
    trajectory, with one row for each time step. The state of a time step is the state
    after the time step.

    Attributes:
        transition_states: The Jacobian of the state of each time step with respect to
            the state of the previous time step, which is the initial state for the
            first time step.
        transition_inputs: The Jacobian of the state of each time step with respect to
            the control input of the time step.
        cost_states: The gradient of the total cost with respect to the state of each
            time step.
        cost_inputs: The gradient of the total cost with respect to the control input
            of each time step.
        cost_states_states: The Hessian of the total cost with respect to the state of
            each time step.
        cost_inputs_inputs: The Hessian of the total cost with respect to the control
            input of each time step.
    """

    transition_states: Float[JaxArray, "T D_x D_x"]
    transition_inputs: Float[JaxArray, "T D_x D_u"]
    cost_states: Float[JaxArray, "T D_x"]
    cost_inputs: Float[JaxArray, "T D_u"]
    cost_states_states: Float[JaxArray, "T D_x D_x"]
    cost_inputs_inputs: Float[JaxArray, "T D_u D_u"]


class IlqrDerivativeProvider(Protocol):
    """Computes the derivatives that an iLQR planner needs in each iteration."""

    def __call__(
        self,
        *,
        initial_state: Float[JaxArray, " D_x"],
        states: Float[JaxArray, "T D_x"],
        inputs: Float[JaxArray, "T D_u"],
    ) -> IlqrDerivatives:
        """Returns the derivatives along the trajectory that starts at
        `initial_state`. `inputs` holds the control input of each time step, and
        `states` holds the state after each time step."""
        ...


class IlqrRegularization(Protocol):
    """The regularization μ of an iLQR planner and the rule by which μ changes. An
    implementation must be a JAX pytree."""

    @property
    def value(self) -> Float[JaxArray, ""]:
        """The value of μ, which is added to the diagonal of the second derivative of
        the cost with respect to the control input in the backward pass."""
        ...

    @property
    def exceeded(self) -> Bool[JaxArray, ""]:
        """Whether μ is above the upper bound. An iteration ends without changing the
        control input sequence when an increase puts μ above the upper bound."""
        ...

    def increased(self) -> Self:
        """Returns the regularization for the next attempt of an iteration, after the
        backward pass failed or the line search accepted no step size."""
        ...

    def decreased(self) -> Self:
        """Returns the regularization for the next iteration, after the line search
        accepted a step size."""
        ...


@pytree
@dataclass(frozen=True)
class IlqrStepSizeSelection:
    """The step size that a line search selects.

    Attributes:
        index: The index of the selected step size.
        accepted: Whether the line search accepts the rollout of the selected step
            size.
    """

    index: Int[JaxArray, ""]
    accepted: Bool[JaxArray, ""]


class IlqrLineSearch(Protocol):
    """Selects the step size of an iLQR iteration."""

    @property
    def step_sizes(self) -> Float[JaxArray, " A"]:
        """The step sizes α. One rollout is simulated for each step size, and the
        rollouts of all step sizes are simulated in one batch."""
        ...

    def select(
        self,
        *,
        actual_reductions: Float[JaxArray, " A"],
        expected_reductions: Float[JaxArray, " A"],
    ) -> IlqrStepSizeSelection:
        """Selects a step size, and decides whether the rollout of the selected step
        size is accepted. The actual reduction of a step size is the cost of the nominal
        states and inputs minus the cost of the rollout, and is NaN when the cost of the
        rollout is NaN. The expected reduction is computed from the quadratic
        approximation of the cost."""
        ...


class Ilqr[StateT, InputSequenceT](
    Planner[StateT, InputSequenceT, IlqrControl[InputSequenceT]], Protocol
):
    """A planner that improves the nominal control input sequence with iLQR
    iterations."""

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> IlqrControl[InputSequenceT]:
        """Improves `nominal_input` with iLQR iterations, starting from
        `initial_state`."""
        ...
