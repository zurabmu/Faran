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
        costs: The cost of each time step of the rollout of the nominal input in row 0,
            and of the rollout after iteration i in row i.
    """

    costs: Float[JaxArray, "I T"]


@pytree
@dataclass(frozen=True)
class IlqrControl[InputSequenceT]:
    """Control input sequences that an iLQR planner step returns.

    Attributes:
        optimal: The control input sequence after the last iteration.
        nominal: Control input sequence that the next planner step starts from.
        debug: Data for inspecting the planner step.
    """

    optimal: InputSequenceT
    nominal: InputSequenceT
    debug: IlqrDebugData


class IlqrRegularization(Protocol):
    """The regularization μ of an iLQR planner and the rule by which μ changes. An
    implementation must be a JAX pytree, because the planner passes the regularization
    through compiled loops."""

    @property
    def value(self) -> Float[JaxArray, ""]:
        """The regularization μ, which is added to the diagonal of the second derivative
        of the cost with respect to the control inputs."""
        ...

    @property
    def exceeded(self) -> Bool[JaxArray, ""]:
        """Whether μ is above the upper bound. When an increase leaves μ above the upper
        bound, the iteration ends, and the control input sequence stays as it was."""
        ...

    def increased(self) -> Self:
        """Returns the regularization after a backward pass failed or a line search
        rejected every step size."""
        ...

    def decreased(self) -> Self:
        """Returns the regularization after a line search accepted a step size."""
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
    @property
    def step_sizes(self) -> Float[JaxArray, " A"]:
        """The step sizes α for which an iteration rolls out the feedforward inputs and
        the feedback gains, as one batch."""
        ...

    def select(
        self,
        *,
        actual_reductions: Float[JaxArray, " A"],
        expected_reductions: Float[JaxArray, " A"],
    ) -> IlqrStepSizeSelection:
        """Selects one of the step sizes, and decides whether the rollout of the
        selected step size is accepted. The actual reduction of a step size is the cost
        of the nominal trajectory minus the cost of the rollout, and is NaN when the
        cost of the rollout is NaN. The expected reduction is computed from the
        quadratic approximation of the cost."""
        ...


class Ilqr[StateT, InputSequenceT](
    Planner[StateT, InputSequenceT, IlqrControl[InputSequenceT]], Protocol
):
    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> IlqrControl[InputSequenceT]:
        """Improves `nominal_input` with iLQR iterations, starting from
        `initial_state`."""
        ...
