---
status: draft
---

# Cost Functions

MPPI sums the costs of each rollout over the horizon and weights the rollouts with a softmax over the total costs[@Williams2018]. A rollout with a lower total cost gets a higher weight.

| Category | Functions | Purpose |
|----------|-----------|---------|
| [Tracking](tracking.md) | Contouring, Lag, Progress, Planar Pose Tracking | Follow a reference path (MPCC) or a pose trajectory |
| [Safety](safety.md) | Collision, Boundary | Avoid collisions with obstacles and stay inside a corridor |
| [Comfort](comfort.md) | Control Smoothing, Control Effort | Keep the control inputs smooth and small |
| [Goal](goal.md) | Goal | Reach a goal position |

## CostFunction Protocol

::: faran.types.CostFunction
    options:
      show_root_heading: true
      heading_level: 3

## Combining Costs

`costs.combined` creates a `CombinedCost` from any number of cost functions.

```python
from faran.numpy import costs

total = costs.combined(
    costs.tracking.contouring(...),
    costs.tracking.lag(...),
    costs.tracking.progress(...),
    costs.safety.collision(...),
    costs.comfort.control_smoothing(...),
)
```

::: faran.costs.combined.CombinedCost
    options:
      show_root_heading: true
      heading_level: 3

Any callable that implements the `CostFunction` protocol can be passed to `costs.combined`.

\bibliography
