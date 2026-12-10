---
status: draft
---

# Comfort Costs

## Control Smoothing Cost

Equation [](#equation-control-smoothing) shows the control smoothing cost[@Liniger2015].

/// equation | equation-control-smoothing

$$
J_s = \sum_{d} w_d \, (\mathbf{u}_{t,d} - \mathbf{u}_{t-1,d})^2
$$

- $J_s$ is the control smoothing cost at time step $t$.
- $w_d$ is the weight of control dimension $d$.
- $\mathbf{u}_{t,d}$ is control input $d$ at time step $t$.

///

```python
from faran.numpy import costs
import numpy as np

smoothing = costs.comfort.control_smoothing(
    weights=np.array([5.0, 20.0, 5.0]),
)
```

/// backends

::: faran.costs.basic.NumPyControlSmoothingCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.accelerated.JaxControlSmoothingCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Control Effort Cost

The control effort cost of equation [](#equation-control-effort) is a weighted sum of the squared control inputs[@Williams2017].

/// equation | equation-control-effort

$$
J_n = \sum_{d} w_d \, \mathbf{u}_{t,d}^2
$$

- $J_n$ is the control effort cost at time step $t$.
- $w_d$ is the weight of control dimension $d$.
- $\mathbf{u}_{t,d}$ is control input $d$ at time step $t$.

///

```python
effort = costs.comfort.control_effort(
    weights=np.array([0.1, 0.5, 0.1]),
)
```

/// backends

::: faran.costs.basic.NumPyControlEffortCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.accelerated.JaxControlEffortCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

\bibliography
