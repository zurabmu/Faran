from typing import Final

from faran.trajectories.pose import (
    JaxConstantPlanarPoseTrajectory,
    JaxCircularPlanarPoseTrajectory,
    JaxMinimumJerkPlanarPoseTrajectory,
    JaxSinusoidalPlanarPoseTrajectory,
    JaxSummedPlanarPoseTrajectory,
)


class trajectory:
    class planar:
        class pose:
            constant: Final = JaxConstantPlanarPoseTrajectory.create
            circle: Final = JaxCircularPlanarPoseTrajectory.create
            minimum_jerk: Final = JaxMinimumJerkPlanarPoseTrajectory.create
            sinusoid: Final = JaxSinusoidalPlanarPoseTrajectory.create
            sum: Final = JaxSummedPlanarPoseTrajectory.create
