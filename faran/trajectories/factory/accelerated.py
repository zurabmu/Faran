from typing import Final

from faran.trajectories.pose import JaxPoseTrajectory


class trajectory:
    class pose:
        """Trajectories of planar poses over time."""

        constant: Final = JaxPoseTrajectory.constant
        circle: Final = JaxPoseTrajectory.circle
        minimum_jerk: Final = JaxPoseTrajectory.minimum_jerk
        sinusoid: Final = JaxPoseTrajectory.sinusoid
        sum: Final = JaxPoseTrajectory.sum
