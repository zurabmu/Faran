from typing import Final

from faran.trajectories.pose import (
    NumPyConstantPlanarPoseTrajectory,
    NumPyCircularPlanarPoseTrajectory,
    NumPyMinimumJerkPlanarPoseTrajectory,
    NumPySinusoidalPlanarPoseTrajectory,
    NumPySummedPlanarPoseTrajectory,
)


class trajectory:
    class planar:
        class pose:
            constant: Final = NumPyConstantPlanarPoseTrajectory.create
            circle: Final = NumPyCircularPlanarPoseTrajectory.create
            minimum_jerk: Final = NumPyMinimumJerkPlanarPoseTrajectory.create
            sinusoid: Final = NumPySinusoidalPlanarPoseTrajectory.create
            sum: Final = NumPySummedPlanarPoseTrajectory.create
