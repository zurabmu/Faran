from typing import Protocol, Self
from dataclasses import dataclass

from faran.types.array import Array

from jaxtyping import Float


@dataclass(frozen=True)
class NumPyIlqrDerivatives:
    """The first and second derivatives of the transition function and the cost
    along a trajectory, with one row for each time step. The state of a time step is
    the state after the time step.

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

    transition_states: Float[Array, "T D_x D_x"]
    transition_inputs: Float[Array, "T D_x D_u"]
    cost_states: Float[Array, "T D_x"]
    cost_inputs: Float[Array, "T D_u"]
    cost_states_states: Float[Array, "T D_x D_x"]
    cost_inputs_inputs: Float[Array, "T D_u D_u"]


class NumPyIlqrDerivativeProvider(Protocol):
    """Computes the derivatives that an iLQR planner needs in each iteration."""

    def __call__(
        self,
        *,
        initial_state: Float[Array, " D_x"],
        states: Float[Array, "T D_x"],
        inputs: Float[Array, "T D_u"],
    ) -> NumPyIlqrDerivatives:
        """Returns the derivatives along the trajectory that starts at
        `initial_state`. `inputs` holds the control input of each time step, and
        `states` holds the state after each time step."""
        ...


class NumPyIlqrRegularization(Protocol):
    """The regularization μ of an iLQR planner and the rule by which μ changes."""

    @property
    def value(self) -> float:
        """The value of μ, which is added to the diagonal of the second derivative of
        the cost with respect to the control input in the backward pass."""
        ...

    @property
    def exceeded(self) -> bool:
        """Whether μ is above the upper bound. An iteration ends without changing the
        control input sequence when μ is above the upper bound after a change."""
        ...

    def increased(self) -> Self:
        """Returns the regularization for the next attempt of an iteration, after the
        backward pass fails."""
        ...

    def after_line_search(
        self, *, accepted: bool, actual_reduction: float, expected_reduction: float
    ) -> Self:
        """Returns the regularization after a line search. The regularization is used
        in the next iteration when the line search accepts the selected step size, and
        in the next attempt of the same iteration otherwise. The reductions are those of
        the selected step size."""
        ...


class NumPyIlqrSearchDirection(Protocol):
    """The feedforward inputs and the feedback gains of an iLQR iteration, along which
    a line search selects a step size."""

    @property
    def nominal_cost(self) -> float:
        """The cost of the nominal states and inputs."""
        ...

    def costs(self, step_sizes: Float[Array, " A"]) -> Float[Array, " A"]:
        """Simulates one trajectory for each step size, in one batch, and returns the
        cost of each trajectory. The cost of a trajectory can be NaN, for example when
        the simulation diverges."""
        ...

    def expected_reductions(self, step_sizes: Float[Array, " A"]) -> Float[Array, " A"]:
        """Returns the expected cost reduction of each step size, which is computed
        from the quadratic approximation of the cost."""
        ...


@dataclass(frozen=True)
class NumPyIlqrStepSizeSelection:
    """The step size that a line search selects.

    Attributes:
        step_size: The selected step size.
        accepted: Whether the line search accepts the selected step size.
    """

    step_size: float
    accepted: bool


class NumPyIlqrLineSearch(Protocol):
    """Selects the step size of an iLQR iteration."""

    def search(self, direction: NumPyIlqrSearchDirection) -> NumPyIlqrStepSizeSelection:
        """Selects a step size along `direction`, and decides whether the step size is
        accepted."""
        ...
