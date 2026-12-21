---
status: draft
---

# Safety Costs

## Collision Cost

The collision cost is computed from the hinge loss in equation [](#equation-collision) on the signed distance of each ego part[@Schulman2013]. Algorithm [](#algorithm-collision-cost) shows how the cost of a rollout at a time step is computed from samples of the obstacle states.

/// equation | equation-collision

$$
J = \sum_{i=1}^{V} \max(0,\; d_0^{(i)} - d_i)
$$

- $J$ is the collision cost for one sample of the obstacle states, before weighting.
- $V$ is the number of ego parts.
- $d_i$ is the signed distance of ego part $i$.
- $d_0^{(i)}$ is the distance threshold of ego part $i$.

///

/// algorithm | algorithm-collision-cost
    name: Collision cost

1. **if** there are no obstacles

    1. **return** $0$

1. **for** $n = 1, \dots, N$

    1. $\mathcal{O}^{(n)} \gets \operatorname{sample}(\mathcal{O})$

        The obstacle pose sampler draws the sample from the predicted distribution of the obstacle states.

    1. $d_1^{(n)}, \dots, d_V^{(n)} \gets \operatorname{distance}(\mathsf{x}, \mathcal{O}^{(n)})$

        The distance function computes the signed distance between each ego part and the nearest obstacle of the sample.

    1. $J^{(n)} \gets$ equation [](#equation-collision) $(d_1^{(n)}, \dots, d_V^{(n)})$

1. $J_{\text{col}} \gets k_{\text{col}} \, \rho(J^{(1)}, \dots, J^{(N)})$

    The [risk metric](risk.md) $\rho$ reduces the costs of the samples to one cost. Without a risk metric, one sample is drawn, and the risk is the cost of the sample.

1. **return** $J_{\text{col}}$

Input

- $\mathsf{x}$ is the state of the rollout at the time step.
- $\mathcal{O}$ is the predicted distribution of the obstacle states at the time step.
- $N$ is the sample count of the risk metric, `sample_count`.
- $\rho$ is the risk metric.
- $k_{\text{col}}$ is the collision weight.

Output

- $J_{\text{col}}$ is the collision cost of the rollout at the time step.

///

```python
from faran.numpy import costs, obstacles, risk
import numpy as np

collision = costs.safety.collision(
    obstacle_states=provider,
    sampler=obstacles.sampler.gaussian(seed=44),
    distance=distance_extractor,
    distance_threshold=np.array([0.5, 0.5, 0.5]),
    weight=1500.0,
    metric=risk.cvar(alpha=0.95, sample_count=50),
)
```

/// backends

::: faran.costs.collision.basic.NumPyCollisionCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.collision.accelerated.JaxCollisionCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Boundary Cost

The boundary cost is the hinge loss of equation [](#equation-collision) on the signed distance from the corridor boundary, with the threshold $d_0$, multiplied by the weight $k_{\text{boundary}}$. [Boundary](../boundary/index.md) describes the available boundary types.

/// backends

::: faran.costs.boundary.basic.NumPyBoundaryCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.costs.boundary.accelerated.JaxBoundaryCost
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Distance Functions

### Circle Distance

Several circles approximate the shape of the ego vehicle and the shape of each obstacle[@Tolksdorf2024].

/// backends

::: faran.costs.distance.circles.basic.NumPyCircleDistanceExtractor
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - create

::: faran.costs.distance.circles.accelerated.JaxCircleDistanceExtractor
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - create

///

### SAT Distance

The SAT distance is computed with the separating axis theorem[@Gottschalk1997].

/// backends

::: faran.costs.distance.sat.basic.NumPySatDistanceExtractor
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - create

::: faran.costs.distance.sat.accelerated.JaxSatDistanceExtractor
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - create

///

\bibliography
