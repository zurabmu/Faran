from typing import Final

from faran_visualizer.visualization import Info

import numpy as np


class ego_info:
    """The info rows of the time, position, heading and path progress of the ego."""

    time: Final = Info(label="Time", unit="s")
    x: Final = Info(label="X", unit="m")
    y: Final = Info(label="Y", unit="m")
    heading: Final = Info(label="Heading", unit="°")
    path_parameter: Final = Info(label="Path Parameter", unit="m")
    progress: Final = Info(label="Progress", unit="%")
    rows: Final = (time, x, y, heading, path_parameter, progress)

    @staticmethod
    def numbers(
        *,
        time: float,
        x: float,
        y: float,
        heading: float,
        path_parameter: float,
        path_length: float,
    ) -> dict[Info, float]:
        """Returns the number of each row at one step. `heading` is in radians and is
        shown in degrees."""
        return {
            ego_info.time: time,
            ego_info.x: x,
            ego_info.y: y,
            ego_info.heading: float(np.degrees(heading)),
            ego_info.path_parameter: path_parameter,
            ego_info.progress: 100 * path_parameter / path_length,
        }
