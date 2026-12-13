from typing import Protocol, Self

from faran.types.time import Time


class ObstacleSimulator[ObstacleStatesForTimeStepT, TimeT: Time = Time](Protocol):
    def step(self) -> ObstacleStatesForTimeStepT:
        """Advances the obstacle simulation by one time step and returns the new states."""
        ...

    def with_time(self, time: TimeT) -> Self:
        """Returns a new simulator whose steps are the time steps of `time`."""
        ...

    @property
    def obstacle_count(self) -> int:
        """Returns the number of obstacles being simulated."""
        ...
