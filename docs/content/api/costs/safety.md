---
status: draft
---

# Safety Costs

## Collision Cost

Equation [](#equation-collision) shows the collision cost, a hinge loss on the signed distance of each ego part[@Schulman2013].

/// equation | equation-collision

$$
J_{\text{col}} = \sum_{i=1}^{V} k_{\text{col}} \max(0,\; d_0^{(i)} - d_i)
$$

- $V$ is the number of ego parts.
- $d_i$ is the signed distance of ego part $i$.
- $d_0^{(i)}$ is the distance threshold of ego part $i$.
- $k_{\text{col}}$ is the collision weight.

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

The boundary cost applies the hinge loss of equation [](#equation-collision) to the signed distance from the corridor boundary, with the threshold $d_0$ and the weight $k_{\text{boundary}}$. [Boundary](../boundary/index.md) describes the available boundary types.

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
