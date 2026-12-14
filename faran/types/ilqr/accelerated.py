from typing import Protocol, Self
from dataclasses import dataclass

from faran.types.pytrees import pytree
from faran.types.ilqr.register import register_shared_types_as_pytrees

from jaxtyping import Array as JaxArray, Bool, Float

register_shared_types_as_pytrees()


@pytree
@dataclass(frozen=True)
class JaxIlqrDerivatives:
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

    transition_states: Float[JaxArray, "T D_x D_x"]
    transition_inputs: Float[JaxArray, "T D_x D_u"]
    cost_states: Float[JaxArray, "T D_x"]
    cost_inputs: Float[JaxArray, "T D_u"]
    cost_states_states: Float[JaxArray, "T D_x D_x"]
    cost_inputs_inputs: Float[JaxArray, "T D_u D_u"]


class JaxIlqrDerivativeProvider(Protocol):
    """Computes the derivatives that an iLQR planner needs in each iteration."""

    def __call__(
        self,
        *,
        initial_state: Float[JaxArray, " D_x"],
        states: Float[JaxArray, "T D_x"],
        inputs: Float[JaxArray, "T D_u"],
    ) -> JaxIlqrDerivatives:
        """Returns the derivatives along the trajectory that starts at
        `initial_state`. `inputs` holds the control input of each time step, and
        `states` holds the state after each time step."""
        ...


class JaxIlqrRegularization(Protocol):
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
        control input sequence when μ is above the upper bound after a change."""
        ...

    def increased(self) -> Self:
        """Returns the regularization for the next attempt of an iteration, after the
        backward pass fails."""
        ...

    def after_line_search(
        self,
        *,
        accepted: Bool[JaxArray, ""],
        actual_reduction: Float[JaxArray, ""],
        expected_reduction: Float[JaxArray, ""],
    ) -> Self:
        """Returns the regularization after a line search. The regularization is used
        in the next iteration when the line search accepts the selected step size, and
        in the next attempt of the same iteration otherwise. The reductions are those of
        the selected step size."""
        ...


class JaxIlqrSearchDirection(Protocol):
    """The feedforward inputs and the feedback gains of an iLQR iteration, along which
    a line search selects a step size."""

    @property
    def nominal_cost(self) -> Float[JaxArray, ""]:
        """The cost of the nominal states and inputs."""
        ...

    def costs(self, step_sizes: Float[JaxArray, " A"]) -> Float[JaxArray, " A"]:
        """Simulates one trajectory for each step size, in one batch, and returns the
        cost of each trajectory. The cost of a trajectory can be NaN, for example when
        the simulation diverges."""
        ...

    def expected_reductions(
        self, step_sizes: Float[JaxArray, " A"]
    ) -> Float[JaxArray, " A"]:
        """Returns the expected cost reduction of each step size, which is computed
        from the quadratic approximation of the cost."""
        ...


@pytree
@dataclass(frozen=True)
class JaxIlqrStepSizeSelection:
    """The step size that a line search selects.

    Attributes:
        step_size: The selected step size.
        accepted: Whether the line search accepts the selected step size.
    """

    step_size: Float[JaxArray, ""]
    accepted: Bool[JaxArray, ""]


class JaxIlqrLineSearch(Protocol):
    """Selects the step size of an iLQR iteration."""

    def search(self, direction: JaxIlqrSearchDirection) -> JaxIlqrStepSizeSelection:
        """Selects a step size along `direction`, and decides whether the step size is
        accepted."""
        ...
