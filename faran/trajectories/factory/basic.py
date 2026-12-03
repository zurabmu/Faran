from typing import Final

from faran.trajectories.pose import (
    NumPyConstantPoseTrajectory,
    NumPyCircularPoseTrajectory,
    NumPyMinimumJerkPoseTrajectory,
    NumPySinusoidalPoseTrajectory,
    NumPySummedPoseTrajectory,
)


class trajectory:
    class planar:
        class pose:
            constant: Final = NumPyConstantPoseTrajectory.create
            circle: Final = NumPyCircularPoseTrajectory.create
            minimum_jerk: Final = NumPyMinimumJerkPoseTrajectory.create
            sinusoid: Final = NumPySinusoidalPoseTrajectory.create
            sum: Final = NumPySummedPoseTrajectory.create
