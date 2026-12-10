from typing import Protocol
from dataclasses import dataclass

from faran.types.pytrees import pytree
from faran.types.mppi import Planner

from jaxtyping import Array as JaxArray, Float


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
