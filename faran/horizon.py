from dataclasses import dataclass

from faran.types import Array

from jaxtyping import Float

import numpy as np


@dataclass(kw_only=True, frozen=True)
class HorizonTimes:
    horizon: int
    time_step_size: float

    @staticmethod
    def create(*, horizon: int, time_step_size: float) -> "HorizonTimes":
        assert horizon > 0, f"The horizon must be positive, found {horizon}."
        assert time_step_size > 0.0, (
            f"The time step size must be positive, found {time_step_size}."
        )

        return HorizonTimes(horizon=horizon, time_step_size=time_step_size)

    def step_ends(self, *, start: float) -> Float[Array, " T"]:
        return start + self.time_step_size * np.arange(1, self.horizon + 1)
