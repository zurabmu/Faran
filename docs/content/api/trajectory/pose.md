---
status: draft
---

# Pose Trajectories

Planar poses $(x, y, \theta)$ as functions of time. Querying a pose trajectory at times in seconds returns the pose, the velocity and the acceleration at each time, which a tracking cost can use as its reference.

| Trajectory | Description | Factory |
|------------|-------------|---------|
| Constant | Stays at one pose | `trajectory.pose.constant(...)` |
| Circle | Moves counterclockwise around a circle at constant speed | `trajectory.pose.circle(...)` |
| Minimum jerk | Moves from one pose to another, starting and ending at rest | `trajectory.pose.minimum_jerk(...)` |
| Sinusoid | Oscillates each component of the pose about a center pose | `trajectory.pose.sinusoid(...)` |
| Sum | Adds several trajectories component by component | `trajectory.pose.sum(...)` |

The minimum-jerk trajectory moves each component of the pose with the profile in equation [](#equation-minimum-jerk).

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
from faran.numpy import trajectory

hand = trajectory.pose.sum(
    [
        trajectory.pose.circle(center=(0.0, 0.0), radius=0.2, period=4.0),
        trajectory.pose.minimum_jerk(
            start=(0.5, 1.0, 0.0), end=(1.5, 1.0, 0.0), duration=5.0
        ),
    ]
)
reference = hand.query(np.linspace(0.0, 5.0, 51))
reference.poses()          # shape: (T, 3)
reference.velocities()     # shape: (T, 3)
reference.accelerations()  # shape: (T, 3)
```

## Pose Trajectory Protocol

::: faran.types.PoseTrajectory
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PoseReference
    options:
      show_root_heading: true
      heading_level: 3

/// backends

::: faran.trajectories.pose.basic
    options:
      show_root_heading: false
      heading_level: 2
      members:
        - NumPyCircularPoseTrajectory
        - NumPyMinimumJerkPoseTrajectory
        - NumPySinusoidalPoseTrajectory

::: faran.trajectories.pose.accelerated.JaxPoseTrajectory
    options:
      show_root_heading: true
      heading_level: 2

///
