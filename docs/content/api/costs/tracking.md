---
status: draft
---

# Tracking Costs

The contouring, lag and progress costs are the path-following objectives of MPCC[@Liniger2015]. `mppi.mpcc(...)` creates all three costs, together with the extractors that the costs need.

The [planar pose tracking cost](#planar-pose-tracking-cost) is for a planar frame that tracks a pose trajectory.

## Contouring Cost

The contouring error $e_c$ in equation [](#equation-contouring) is the deviation orthogonal to the reference path.

/// equation | equation-contouring

$$
\begin{aligned}
J_c &= k_c \, e_c^2 \\
e_c &= \sin(\theta_\phi)(x - x_\phi) - \cos(\theta_\phi)(y - y_\phi)
\end{aligned}
$$

- $J_c$ is the contouring cost at one time step.
- $k_c$ is the contouring weight.
- $e_c$ is the contouring error.
- $(x, y)$ is the vehicle position.
- $(x_\phi, y_\phi)$ is the point on the reference path at path parameter $\phi$.
- $\theta_\phi$ is the heading of the reference path at the point $(x_\phi, y_\phi)$.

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

The lag error $e_l$ in equation [](#equation-lag) is the deviation from the reference point along the tangent of the reference path. The other symbols are the same as in equation [](#equation-contouring).

/// equation | equation-lag

$$
\begin{aligned}
J_l &= k_l \, e_l^2 \\
e_l &= -\cos(\theta_\phi)(x - x_\phi) - \sin(\theta_\phi)(y - y_\phi)
\end{aligned}
$$

- $J_l$ is the lag cost at one time step.
- $k_l$ is the lag weight.
- $e_l$ is the lag error.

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

- $J_p$ is the progress cost at one time step.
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

Equation [](#equation-pose-tracking) shows the cost of the deviation of a planar frame, such as the tip of an arm, from a reference [pose trajectory](../trajectory/pose.md).

/// equation | equation-pose-tracking

$$
\begin{aligned}
J = {} & s \left( k_\parallel e_\parallel^2 + k_\perp e_\perp^2 \right) + 2 k_\theta \left(1 - \cos(\theta - \theta_r)\right) \\
& + \sum_{i \in \{x, y, \theta\}} k_{v,i} \left(v_i - v_{r,i}\right)^2 + \sum_{i \in \{x, y, \theta\}} k_{a,i} \left(a_i - a_{r,i}\right)^2
\end{aligned}
$$

- $J$ is the cost at one time step.
- $s$ is the scale of the position error from equation [](#equation-pose-tolerance).
- $k_\parallel$ is the position weight along the x axis of the reference pose.
- $k_\perp$ is the position weight across the x axis of the reference pose.
- $e_\parallel$ is the position error along the x axis of the reference pose, from equation [](#equation-pose-position-error).
- $e_\perp$ is the position error across the x axis of the reference pose, from equation [](#equation-pose-position-error).
- $k_\theta$ is the angle weight.
- $\theta$ is the angle of the frame in the world frame.
- $\theta_r$ is the angle of the reference.
- $k_{v,i}$ is the velocity weight of coordinate $i$.
- $v_i$ is coordinate $i$ of the velocity $(\dot x, \dot y, \dot\theta)$ of the frame in the world frame.
- $v_{r,i}$ is coordinate $i$ of the velocity of the reference.
- $k_{a,i}$ is the acceleration weight of coordinate $i$.
- $a_i$ is coordinate $i$ of the acceleration of the frame, from equation [](#equation-pose-acceleration).
- $a_{r,i}$ is coordinate $i$ of the acceleration of the reference.

///

The errors, angles, velocities and accelerations in equation [](#equation-pose-tracking) are at the time step of the cost $J$.

The angle term is $k_\theta$ times the squared chordal distance[@Hartley2013] between the points $(\cos\theta, \sin\theta)$ and $(\cos\theta_r, \sin\theta_r)$ on the unit circle. For rotations in the plane, the angle term is also $2 k_\theta$ times the attitude error function of geometric tracking control[@Lee2010]. As a result, angles that differ by $2\pi$ have the same cost. For small angle errors, the angle term is close to $k_\theta (\theta - \theta_r)^2$.

The velocity terms are weighted squared errors of the velocity of the frame from the velocity of the reference, like the velocity error of an end-effector tracking cost[@Minniti2019].

The position error is measured in the frame of the reference pose[@Bhardwaj2022], so that the errors along and across the x axis of the reference pose can be weighted differently. When the angle of the reference is the direction of motion of the trajectory, the position errors are the errors along and across the trajectory. Equation [](#equation-pose-position-error) shows the position errors, with the angle $\theta_r$ of the reference from equation [](#equation-pose-tracking).

/// equation | equation-pose-position-error

$$
\begin{aligned}
e_\parallel &= \cos(\theta_r)(x - x_r) + \sin(\theta_r)(y - y_r) \\
e_\perp &= -\sin(\theta_r)(x - x_r) + \cos(\theta_r)(y - y_r)
\end{aligned}
$$

- $(x, y)$ is the position of the frame in the world frame.
- $(x_r, y_r)$ is the position of the reference.

///

The scale $s$ in equation [](#equation-pose-tolerance) shortens the position error by the tolerance $\delta$. Within the tolerance, the scaled position error is zero. The positions are the same as in equation [](#equation-pose-position-error).

/// equation | equation-pose-tolerance

$$
\begin{aligned}
s &= \begin{cases} \left( \dfrac{\max(0, d - \delta)}{d} \right)^2 & \text{if } d > 0 \\ 0 & \text{if } d = 0 \end{cases} \\
d &= \sqrt{(x - x_r)^2 + (y - y_r)^2}
\end{aligned}
$$

- $d$ is the distance of the frame from the reference position.
- $\delta$ is the tolerance.

///

With equal position weights, the position term is the position weight times the squared distance from the frame to the disk of radius $\delta$ around the reference position. The position term is then the squared part of a zone tracking cost[@DecardiNelson2022] with the disk as the zone, and the squared $\varepsilon$-insensitive loss[@SanchezFernandez2004] of the distance $d$.

The acceleration of the frame is computed from the velocities at consecutive time steps, as equation [](#equation-pose-acceleration) shows.

/// equation | equation-pose-acceleration

$$
a_{i,t} = \frac{v_{i,t} - v_{i,t-1}}{\Delta t}, \quad t > 1
$$

- $a_{i,t}$ is $a_i$ at time step $t$ of the horizon.
- $v_{i,t}$ is $v_i$ at time step $t$.
- $\Delta t$ is the time step size.

///

At the first time step of the horizon, which is time step 1, the acceleration term in equation [](#equation-pose-tracking) is zero.

The cost reads the reference from a provider in every planner step. [`costs.tracking.reference.following`](#faran.costs.pose.basic.NumPyFollowingPlanarPoseReference) creates a reference that follows a pose trajectory. A reference that is not given by a trajectory can be passed to `costs.tracking.reference.external` and replaced with `replace` between planner steps. In the example below, the reference follows a circle, and `start_at` starts the planning horizon at each simulation step.

```python
from faran import PlanarPoint
from faran.numpy import costs, extract, trajectory

circle = trajectory.planar.pose.circle(
    center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
)
reference = costs.tracking.reference.following(
    circle, horizon=horizon, time=time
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
    reference.start_at(step=step)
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
