from typing import Final

from faran.paths.line import JaxLinePath
from faran.paths.waypoints import (
    JaxWaypointsPath,
)


class path:
    line: Final = JaxLinePath.create
    waypoints: Final = JaxWaypointsPath.create
