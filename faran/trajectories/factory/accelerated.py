from typing import Final

from faran.trajectories.pose import (
    JaxConstantPoseTrajectory,
    JaxCircularPoseTrajectory,
    JaxMinimumJerkPoseTrajectory,
    JaxSinusoidalPoseTrajectory,
    JaxSummedPoseTrajectory,
)


class trajectory:
    class pose:
        """Trajectories of planar poses over time."""

        constant: Final = JaxConstantPoseTrajectory.create
        circle: Final = JaxCircularPoseTrajectory.create
        minimum_jerk: Final = JaxMinimumJerkPoseTrajectory.create
        sinusoid: Final = JaxSinusoidalPoseTrajectory.create
        sum: Final = JaxSummedPoseTrajectory.create
