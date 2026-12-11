---
status: draft
---

# Single Integrator Model

Equation [](#equation-integrator) shows the state transition of the single integrator model.

/// equation | equation-integrator

$$
\mathbf{x}_{t+1} = \operatorname{clip}\!\bigl(\mathbf{x}_t + \operatorname{clip}(\mathbf{u}_t,\; v_{\min}, v_{\max}) \cdot \Delta t,\; s_{\min}, s_{\max}\bigr)
$$

- $\mathbf{x}_t$ is the state at time step $t$.
- $\mathbf{u}_t$ is the velocity input.
- $v_{\min}$ and $v_{\max}$ are the velocity limits.
- $s_{\min}$ and $s_{\max}$ are the state limits.
- $\Delta t$ is the time step size.

///

The state $\mathbf{x} \in \mathbb{R}^{D}$ is a position of any dimension $D$, and the control input $\mathbf{u} \in \mathbb{R}^{D}$ is the velocity of that position. The MPCC planner uses an integrator model for the virtual state, which is the path parameter $\phi$ (see the [MPCC configuration](../mppi/index.md)).

```python
from faran.numpy import model, types

integrator = model.integrator.dynamical(
    time=types.time(step_size=0.1),
    velocity_limits=(0.0, 15.0),
    periodic=False,
)
```

/// backends

::: faran.models.integrator.basic.NumPyIntegratorModel
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - transition

::: faran.models.integrator.accelerated.JaxIntegratorModel
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - transition

///
