from typing import Protocol, Sequence


class CostSumFunction[CostsT](Protocol):
    def __call__(self, costs: Sequence[CostsT], *, initial: CostsT) -> CostsT:
        """Returns the sum of `initial` and every element of `costs`."""
        ...
