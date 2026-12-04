---
status: draft
---

# Goal Cost

Penalizes the squared distance to a goal position at each time step, with an extra terminal cost at the last time step[@Williams2017][@Mayne2000]. Equation [](#equation-goal) gives the cost.

/// equation | equation-goal

$$
J_g = (w + \delta_{t,T} \, w_T) \, \lVert \mathbf{p}_t - \mathbf{g} \rVert^2
$$

- $J_g$ is the goal cost at time step $t$.
- $w$ is the weight of every time step.
- $w_T$ is the terminal weight, and $\delta_{t,T}$ is 1 at the last time step $T$ and 0 otherwise.
- $\mathbf{p}_t$ is the position at time step $t$.
- $\mathbf{g}$ is the goal position.

///

```python
from faran import PlanarPoint
from faran.numpy import costs, extract

goal = costs.goal(
    goal=PlanarPoint.of(x=10.0, y=5.0),
    position_extractor=extract.planar.positions(),
    weight=0.6,
    terminal_weight=12.0,
)
```

/// backends

::: faran.costs.basic.NumPyGoalCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.accelerated.JaxGoalCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

\bibliography
