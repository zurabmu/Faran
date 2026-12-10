---
status: draft
---

# model

Dynamics models define how the system state evolves given a control input. The [MPPI](../mppi/index.md) planner uses the model to simulate forward rollouts.

Every model is integrated at a fixed time step $\Delta t$. The page of each model describes how the model is integrated.

## Available Models

| Model | State $\mathsf{x}$ | Controls $\mathsf{u}$ |
| ------- | --------------------- | ------------------------ |
| [Bicycle](bicycle.md) | $[x, y, \theta, v]$ | $[a, \delta]$ |
| [Unicycle](unicycle.md) | $[x, y, \theta]$ | $[v, \omega]$ |
| [Integrator](integrator.md) | $[x_1, \ldots, x_n]$ | $[u_1, \ldots, u_n]$ |
| [Serial chain](serial.md) | $[\mathbf{q}, \dot{\mathbf{q}}]$ | $\boldsymbol{\tau}$ |

## State and Input Limits

The models accept optional limits that clamp state or control values, such as the effort limits of the joints of a serial chain. Omit a limit to leave that dimension unconstrained.

## Obstacle Models

Some dynamics models have a corresponding obstacle variant for [motion prediction](../obstacles/index.md). These propagate observed obstacle states forward using the same kinematics, paired with a [state estimator](../estimation/index.md):

```python
from faran.numpy import model

obstacle_model = model.bicycle.obstacle(
    time_step_size=0.1, wheelbase=2.5, rear_axle_distance=1.0,
)
```

## DynamicalModel Protocol

::: faran.types.DynamicalModel
    options:
      show_root_heading: true
      heading_level: 3
