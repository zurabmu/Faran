from typing import overload
from dataclasses import dataclass

from faran.types.array import Array
from faran.types.time.common import Time

from jaxtyping import Float, Int


@dataclass(frozen=True)
class NumPyTime(Time):
    """Time steps for NumPy components."""

    _step_size: float

    @staticmethod
    def create(*, step_size: float) -> "NumPyTime":
        """Creates time steps of the duration `step_size`, in s, which must be positive."""
        assert step_size > 0.0, (
            f"The time step size must be positive, found {step_size}."
        )

        return NumPyTime(step_size)

    @property
    def step_size(self) -> float:
        return self._step_size

    @overload
    def at(self, steps: int) -> float: ...

    @overload
    def at(self, steps: Int[Array, "*S"]) -> Float[Array, "*S"]: ...

    def at(self, steps: int | Int[Array, "*S"]) -> float | Float[Array, "*S"]:
        return steps * self.step_size
