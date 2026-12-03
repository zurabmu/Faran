from typing import Final

from faran.trajectories.pose import (
    JaxConstantPoseTrajectory,
    JaxCircularPoseTrajectory,
    JaxMinimumJerkPoseTrajectory,
    JaxSinusoidalPoseTrajectory,
    JaxSummedPoseTrajectory,
)


class trajectory:
    class planar:
        class pose:
            constant: Final = JaxConstantPoseTrajectory.create
            circle: Final = JaxCircularPoseTrajectory.create
            minimum_jerk: Final = JaxMinimumJerkPoseTrajectory.create
            sinusoid: Final = JaxSinusoidalPoseTrajectory.create
            sum: Final = JaxSummedPoseTrajectory.create
