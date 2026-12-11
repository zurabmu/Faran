from typing import Any, Protocol
from dataclasses import dataclass

from faran.types.mppi import Planner


@dataclass(frozen=True)
class IlqrDebugData[CostsT]:
    """Data for inspecting an iLQR planner step.

    Attributes:
        costs: The cost of each time step, with one row for the nominal states and
            inputs and one row for each iteration. Row 0 holds the costs of the nominal
            states and inputs, and row i holds the costs after iteration i.
    """

    costs: CostsT


@dataclass(frozen=True)
class IlqrControl[InputSequenceT, CostsT]:
    """The control input sequences that an iLQR planner step returns.

    Attributes:
        optimal: The control input sequence after the last iteration.
        nominal: The control input sequence that the next planner step starts from.
        debug: Data for inspecting the planner step.
    """

    optimal: InputSequenceT
    nominal: InputSequenceT
    debug: IlqrDebugData[CostsT]


class Ilqr[StateT, InputSequenceT, CostsT = Any](
    Planner[StateT, InputSequenceT, IlqrControl[InputSequenceT, CostsT]], Protocol
):
    """A planner that improves the nominal control input sequence with iLQR
    iterations."""

    def step(
        self,
        *,
        nominal_input: InputSequenceT,
        initial_state: StateT,
    ) -> IlqrControl[InputSequenceT, CostsT]:
        """Improves `nominal_input` with iLQR iterations, starting from
        `initial_state`."""
        ...
