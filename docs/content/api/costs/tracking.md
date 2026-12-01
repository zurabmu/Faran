---
status: draft
---

# Tracking Costs

MPCC path-following objectives[@Liniger2015]. Require extractors mapping augmented states to positions and path parameters — provided automatically by `mppi.mpcc(...)`.

The [pose tracking cost](#pose-tracking-cost) makes a planar frame follow a pose trajectory over time.

## Contouring Cost

Lateral (orthogonal) deviation from the reference path, as equation [](#equation-contouring) defines it.

/// equation | equation-contouring

$$
J_c = k_c \, e_c^2, \quad e_c = \sin(\theta_\phi)(x - x_\phi) - \cos(\theta_\phi)(y - y_\phi)
$$

- $e_c$ is the contouring error.
- $k_c$ is the contouring weight.
- $(x, y)$ is the vehicle position.
- $(x_\phi, y_\phi)$ is the point on the reference path at path parameter $\phi$.
- $\theta_\phi$ is the heading of the reference path at that point.

///

/// backends

::: faran.costs.basic.NumPyContouringCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - error

::: faran.costs.accelerated.JaxContouringCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - error

///

## Lag Cost

Longitudinal (tangential) deviation from the reference point, as equation [](#equation-lag) defines it. The remaining symbols are those of equation [](#equation-contouring).

/// equation | equation-lag

$$
J_l = k_l \, e_l^2, \quad e_l = -\cos(\theta_\phi)(x - x_\phi) - \sin(\theta_\phi)(y - y_\phi)
$$

- $e_l$ is the lag error.
- $k_l$ is the lag weight.

///

Same parameters as contouring cost with weight $k_l$.

/// backends

::: faran.costs.basic.NumPyLagCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - error

::: faran.costs.accelerated.JaxLagCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - error

///

## Progress Cost

Rewards forward motion along the reference path with the negative cost in equation [](#equation-progress).

/// equation | equation-progress

$$
J_p = -k_p \, \dot{\phi} \, \Delta t
$$

- $k_p$ is the progress weight.
- $\dot{\phi}$ is the path velocity.
- $\Delta t$ is the time step size.

///

/// backends

::: faran.costs.basic.NumPyProgressCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.accelerated.JaxProgressCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Pose Tracking Cost

Deviation of a planar frame, such as the tip of an arm, from a reference [pose trajectory](../trajectory/pose.md), as equation [](#equation-pose-tracking) defines it. The position error is split along and across the reference pose[@Bhardwaj2022], and the angle error is measured on the circle, so it has no jump at $\pm\pi$.

/// equation | equation-pose-tracking

$$
J = s \left( k_\parallel e_\parallel^2 + k_\perp e_\perp^2 \right) + 2 k_\theta \left(1 - \cos(\theta - \theta_r)\right) + \sum_i k_{v,i} (v_i - v_{r,i})^2 + \sum_i k_{a,i} (a_i - a_{r,i})^2
$$

- $e_\parallel$ and $e_\perp$ are the position errors along and across the x axis of the reference pose.
- $\theta$ and $\theta_r$ are the angles of the frame and the reference.
- $v$ and $v_r$ are the velocities $(\dot x, \dot y, \dot\theta)$ of the frame and the reference. The acceleration $a$ of a time step is the change of $v$ over it, divided by the time step size.
- $s = \left(\max(0, d - \delta) / d\right)^2$ scales the position error, where $d$ is the distance to the reference position and $\delta$ the tolerance. Within the tolerance, the position error is not penalized.

///

The reference is read from a provider in every planner step. A stored reference is replaced between planner steps, so the planner tracks a moving reference without recompiling:

```python
import numpy as np
from faran import PlanarPoint
from faran.numpy import costs, extract, trajectory

circle = trajectory.planar.pose.circle(
    center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
)
horizon_times = time_step_size * np.arange(1, horizon + 1)
reference = costs.tracking.reference.stored(circle.query(horizon_times))
cost = costs.tracking.pose(
    reference=reference,
    frame=extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0)),
    time_step_size=time_step_size,
    position_weights=(2000.0, 2000.0),
    velocity_weights=(20.0, 20.0, 0.0),
)

for step in range(step_count):
    reference.replace(circle.query(step * time_step_size + horizon_times))
    ...
```

/// backends

::: faran.costs.pose.basic.NumPyPoseTrackingCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.pose.accelerated.JaxPoseTrackingCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

\bibliography
