---
status: draft
---

# Kinematic Bicycle Model

The kinematic bicycle model[@Kong2015] describes a wheeled vehicle that is controlled by acceleration and steering.

## Dynamics

The state $[x, y, \theta, v]$ consists of the position, heading and speed of the vehicle. A control input $[a, \delta]$ sets the acceleration and the steering angle. The slip angle $\beta$ at the reference point follows from equation [](#equation-slip-angle), and equation [](#equation-bicycle-transition) shows the state transition.

/// equation | equation-slip-angle

$$
\beta = \arctan\!\left(\frac{l_r}{L} \tan(\delta)\right)
$$

- $\beta$ is the slip angle at the reference point.
- $l_r$ is the distance from the reference point to the rear axle.
- $L$ is the wheelbase.
- $\delta$ is the steering angle.

///

/// equation | equation-bicycle-transition

$$
\begin{aligned}
x_{t+1} &= x_t + v_t \cos(\theta_t + \beta) \, \Delta t \\
y_{t+1} &= y_t + v_t \sin(\theta_t + \beta) \, \Delta t \\
\theta_{t+1} &= \theta_t + \frac{v_t}{L} \cos(\beta) \tan(\delta_t) \, \Delta t \\
v_{t+1} &= v_t + a_t \, \Delta t
\end{aligned}
$$

- $(x_t, y_t)$ is the position of the reference point at time step $t$.
- $\theta_t$ is the heading.
- $v_t$ is the speed.
- $a_t$ is the acceleration.
- $\delta_t$ is the steering angle.
- $\Delta t$ is the time step size.

///

When $l_r = 0$, the slip angle in equation [](#equation-slip-angle) is $\beta = 0$, and equation [](#equation-bicycle-transition) reduces to the standard rear-axle model.

/// live | Kinematic bicycle

```python
--8<-- "docs/snippets/bicycle.py"
```

///

/// backends

::: faran.models.bicycle.basic.NumPyBicycleModel
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - transition

::: faran.models.bicycle.accelerated.JaxBicycleModel
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - transition

///

## Obstacle Model

A [predictor](../predictor/index.md) uses the obstacle model together with a [state estimator](../estimation/index.md) to predict how obstacles move.

The obstacle model assumes a constant steering angle and acceleration (CSAA)[@Schubert2008]. The state of the obstacle model is $\mathsf{x} = [x, y, \theta, v, a, \delta]$, and $a$ and $\delta$ stay constant over the prediction horizon.

/// backends

::: faran.models.bicycle.basic.NumPyBicycleObstacleModel
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - unscented

::: faran.models.bicycle.accelerated.JaxBicycleObstacleModel
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - unscented

///

\bibliography
