---
status: draft
---

# Unicycle Model

The unicycle model[@Oriolo2002] describes a point robot whose linear and angular velocity are controlled directly.

## Dynamics

The state $[x, y, \theta]$ consists of the position and heading of the robot. A control input $[v, \omega]$ sets the linear and the angular velocity. Equation [](#equation-unicycle-transition) shows the state transition.

/// equation | equation-unicycle-transition

$$
\begin{aligned}
x_{t+1} &= x_t + v_t \cos(\theta_t) \, \Delta t \\
y_{t+1} &= y_t + v_t \sin(\theta_t) \, \Delta t \\
\theta_{t+1} &= \theta_t + \omega_t \, \Delta t
\end{aligned}
$$

- $(x_t, y_t)$ is the position at time step $t$.
- $\theta_t$ is the heading.
- $v_t$ is the linear velocity.
- $\omega_t$ is the angular velocity.
- $\Delta t$ is the time step size.

///

/// live | Unicycle

```python
--8<-- "docs/snippets/unicycle.py"
```

///

/// backends

::: faran.models.unicycle.basic.NumPyUnicycleModel
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - transition

::: faran.models.unicycle.accelerated.JaxUnicycleModel
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - transition

///

## Obstacle Model

The obstacle model assumes a constant turn rate and velocity (CTRV)[@Schubert2008]. The state of the obstacle model is $\mathsf{x} = [x, y, \theta, v, \omega]$, and $v$ and $\omega$ stay constant over the prediction horizon.

/// backends

::: faran.models.unicycle.basic.NumPyUnicycleObstacleModel
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - unscented

::: faran.models.unicycle.accelerated.JaxUnicycleObstacleModel
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - unscented

///

\bibliography
