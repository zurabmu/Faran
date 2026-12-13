from typing import Protocol

from faran.types.obstacles.common import ObstacleSimulator
from faran.types.time import NumPyTime


class NumPyObstacleSimulator[ObstacleStatesForTimeStepT](
    ObstacleSimulator[ObstacleStatesForTimeStepT, NumPyTime], Protocol
): ...
