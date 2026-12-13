from typing import Protocol, overload

from faran.types.array import Array

from jaxtyping import Float, Int


class Time(Protocol):
    """The time configuration of a simulation or a plan."""

    @property
    def step_size(self) -> float:
        """The duration of a time step, in s."""
        ...

    @overload
    def at(self, steps: int) -> float:
        """Returns the time from step 0 to step `steps`, in s."""
        ...

    @overload
    def at(self, steps: Int[Array, "*S"]) -> Float[Array, "*S"]:
        """Returns the time from step 0 to each step in `steps`, in s."""
        ...
