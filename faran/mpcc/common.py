from typing import NamedTuple


class MpccMppiSetup[MppiT, ModelT, ContouringCostT, LagCostT](NamedTuple):
    """An MPPI planner for MPCC, together with the augmented model and the contouring
    and lag costs that the planner uses."""

    mppi: MppiT
    model: ModelT
    contouring_cost: ContouringCostT
    lag_cost: LagCostT
