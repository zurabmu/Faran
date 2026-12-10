---
status: draft
---

# model

A dynamical model defines how a control input changes the state of a system. The [MPPI](../mppi/index.md) and [iLQR](../ilqr/index.md) planners use the dynamical model to simulate the rollouts.

## Available Models

| Model | State $\mathsf{x}$ | Control input $\mathsf{u}$ |
| ------- | --------------------- | ------------------------ |
| [Bicycle](bicycle.md) | $[x, y, \theta, v]$ | $[a, \delta]$ |
| [Unicycle](unicycle.md) | $[x, y, \theta]$ | $[v, \omega]$ |
| [Integrator](integrator.md) | $[x_1, \ldots, x_n]$ | $[u_1, \ldots, u_n]$ |
| [Serial chain](serial.md) | $[\mathbf{q}, \dot{\mathbf{q}}]$ | $\boldsymbol{\tau}$ |

## Obstacle Models

Some dynamical models have an obstacle model for [motion prediction](../obstacles/index.md). An obstacle model propagates the observed obstacle states forward with the kinematics of the dynamical model, and is used together with a [state estimator](../estimation/index.md). The obstacle model of the bicycle is created with:

```python
from faran.numpy import model, types

obstacle_model = model.bicycle.obstacle(
    time=types.time(step_size=0.1), wheelbase=2.5, rear_axle_distance=1.0,
)
```

## DynamicalModel Protocol

::: faran.types.DynamicalModel
    options:
      show_root_heading: true
      heading_level: 3

## Transitions

The JAX models offer a transition for each time step of a horizon, which simulates one time step from the state of each rollout. The [iLQR](../ilqr/index.md) planner simulates and differentiates the model through the transitions. The transitions of a [serial chain](serial.md) on a moving mount or with a tip wrench differ between time steps, and the transitions of the other models are the same at every time step.

::: faran.types.JaxTransitionModel
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxTransition
    options:
      show_root_heading: true
      heading_level: 3
