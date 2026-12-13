from typing import Protocol

from faran.types.obstacles.common import ObstacleSimulator
from faran.types.time import JaxTime


class JaxObstacleSimulator[ObstacleStatesForTimeStepT](
    ObstacleSimulator[ObstacleStatesForTimeStepT, JaxTime], Protocol
): ...
