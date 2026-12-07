---
status: draft
---

# Planar Pose Trajectories

A pose trajectory gives a planar pose $(x, y, \theta)$ as a function of time. Querying a pose trajectory at times in seconds returns the poses at those times, together with their velocities and accelerations.

| Trajectory | Description | Factory |
|------------|-------------|---------|
| Constant | The same pose at all times | `trajectory.planar.pose.constant(...)` |
| Circle | Counterclockwise motion around a circle at constant speed | `trajectory.planar.pose.circle(...)` |
| Minimum jerk | Motion from one pose to another that starts and ends at rest | `trajectory.planar.pose.minimum_jerk(...)` |
| Sinusoid | Oscillation of each coordinate of the pose about a center pose | `trajectory.planar.pose.sinusoid(...)` |
| Sum | The sum of several trajectories, coordinate by coordinate | `trajectory.planar.pose.sum(...)` |

Each coordinate of a minimum-jerk trajectory follows the profile in equation [](#equation-minimum-jerk), which minimizes the integral of the squared jerk over the motion[@Flash1985].

/// equation | equation-minimum-jerk

$$
p(t) = p_\text{start} + \left(10 \tau^3 - 15 \tau^4 + 6 \tau^5\right) \left(p_\text{end} - p_\text{start}\right), \quad \tau = \operatorname{clip}\left(\frac{t - t_0}{T}, 0, 1\right)
$$

- $p_\text{start}$ and $p_\text{end}$ are the poses before and after the motion.
- $t_0$ is the start time and $T$ the duration of the motion.

///

## Usage

```python
import numpy as np
from faran import PlanarPoint, PlanarPose
from faran.numpy import trajectory

hand = trajectory.planar.pose.sum(
    [
        trajectory.planar.pose.circle(
            center=PlanarPoint.origin(), radius=0.2, period=4.0
        ),
        trajectory.planar.pose.minimum_jerk(
            start=PlanarPose.of(x=0.5, y=1.0, angle=0.0),
            end=PlanarPose.of(x=1.5, y=1.0, angle=0.0),
            duration=5.0,
        ),
    ]
)
reference = hand.query(np.linspace(0.0, 5.0, 51))
reference.poses().x()                # shape: (T,)
reference.velocities().angle()       # shape: (T,)
np.asarray(reference.accelerations())  # shape: (T, 3)
```

## Planar Pose Trajectory Protocol

::: faran.types.PlanarPose
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PlanarPoint
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PlanarAmplitude
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PlanarPoseTrajectory
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PlanarPoseReference
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PlanarPoseCoordinates
    options:
      show_root_heading: true
      heading_level: 3

/// backends

::: faran.trajectories.pose.basic
    options:
      show_root_heading: false
      heading_level: 2
      members:
        - NumPyConstantPlanarPoseTrajectory
        - NumPyCircularPlanarPoseTrajectory
        - NumPyMinimumJerkPlanarPoseTrajectory
        - NumPySinusoidalPlanarPoseTrajectory
        - NumPySummedPlanarPoseTrajectory

::: faran.trajectories.pose.accelerated
    options:
      show_root_heading: false
      heading_level: 2
      members:
        - JaxConstantPlanarPoseTrajectory
        - JaxCircularPlanarPoseTrajectory
        - JaxMinimumJerkPlanarPoseTrajectory
        - JaxSinusoidalPlanarPoseTrajectory
        - JaxSummedPlanarPoseTrajectory

///

\bibliography
