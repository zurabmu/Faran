---
status: draft
---

# Tracking Costs

The contouring, lag and progress costs are the path-following objectives of MPCC[@Liniger2015]. `mppi.mpcc(...)` creates all three costs, together with the extractors that the costs need.

The [planar pose tracking cost](#planar-pose-tracking-cost) is for a planar frame that tracks a pose trajectory.

## Contouring Cost

Equation [](#equation-contouring) defines the contouring error $e_c$ as the deviation orthogonal to the reference path.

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

The lag error $e_l$ in equation [](#equation-lag) is the deviation from the reference point along the tangent of the reference path. Equation [](#equation-contouring) defines the remaining symbols.

/// equation | equation-lag

$$
J_l = k_l \, e_l^2, \quad e_l = -\cos(\theta_\phi)(x - x_\phi) - \sin(\theta_\phi)(y - y_\phi)
$$

- $e_l$ is the lag error.
- $k_l$ is the lag weight.

///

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

The progress cost in equation [](#equation-progress) is negative, so that a rollout that moves farther along the reference path has a lower cost.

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

## Planar Pose Tracking Cost

Equation [](#equation-pose-tracking) shows the cost of the deviation of a planar frame, such as the tip of an arm, from a reference [pose trajectory](../trajectory/pose.md). The position error is measured in the frame of the reference pose[@Bhardwaj2022], so that the error along the trajectory and the error away from the trajectory can be weighted differently. Because the angle error is measured on the circle, the angle error has no jump at $\pm\pi$.

/// equation | equation-pose-tracking

$$
J = s \left( k_\parallel e_\parallel^2 + k_\perp e_\perp^2 \right) + 2 k_\theta \left(1 - \cos(\theta - \theta_r)\right) + \sum_i k_{v,i} (v_i - v_{r,i})^2 + \sum_i k_{a,i} (a_i - a_{r,i})^2
$$

- $e_\parallel$ and $e_\perp$ are the position errors along and across the x axis of the reference pose.
- $\theta$ and $\theta_r$ are the angles of the frame and the reference.
- $v$ and $v_r$ are the velocities $(\dot x, \dot y, \dot\theta)$ of the frame and the reference, in the world frame. The acceleration $a$ of a time step is the change of $v$ over the time step, divided by the time step size.
- $s = \left(\max(0, d - \delta) / d\right)^2$ scales the position error, where $d$ is the distance to the reference position and $\delta$ is the tolerance.

///

The cost reads the reference from a provider in every planner step. [`costs.tracking.reference.following`](#faran.costs.pose.basic.NumPyFollowingPlanarPoseReference) creates a reference that follows a pose trajectory. A reference that is not given by a trajectory can be passed to `costs.tracking.reference.external` and replaced with `replace` between planner steps. In the example below, the reference follows a circle, and `start_at` sets the start of the planning horizon to the time of each simulation step.

```python
from faran import PlanarPoint
from faran.numpy import costs, extract, trajectory

circle = trajectory.planar.pose.circle(
    center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
)
reference = costs.tracking.reference.following(
    circle, horizon=horizon, time_step_size=time.step_size
)
cost = costs.tracking.planar_pose(
    reference=reference,
    frame=extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0)),
    time=time,
    # The weights and the tolerance are optional. A weight left out is zero.
    position_weights={"along": 2000.0, "across": 2000.0},
    angle_weight=1.0,
    velocity_weights={"x": 20.0, "y": 20.0, "angle": 1.0},
    acceleration_weights={"x": 0.1, "y": 0.1, "angle": 0.01},
    tolerance=0.005,  # in m
)

for step in range(step_count):
    reference.start_at(time=time.at(step))
    ...
```

/// backends

::: faran.costs.pose.basic.NumPyPlanarPoseTrackingCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.pose.accelerated.JaxPlanarPoseTrackingCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.costs.pose.basic.NumPyFollowingPlanarPoseReference
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.pose.accelerated.JaxFollowingPlanarPoseReference
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

::: faran.types.FollowingPoseReference
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
