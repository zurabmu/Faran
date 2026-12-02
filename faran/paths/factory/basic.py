from typing import Final

from faran.paths.line import NumPyLinePath
from faran.paths.waypoints import (
    NumPyWaypointsPath,
)


class path:
    line: Final = NumPyLinePath.create
    waypoints: Final = NumPyWaypointsPath.create
