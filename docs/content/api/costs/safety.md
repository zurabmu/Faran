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

The SAT distance is computed with the separating axis theorem[@Gottschalk1997], as algorithm [](#algorithm-sat-distance) shows. The ego vehicle has one part, and the distance of the part is computed from the convex polygons of the ego vehicle and the obstacles.

/// algorithm | algorithm-sat-distance
    name: SAT distance

1. **for** each obstacle $k$

    An obstacle whose sampled pose is missing has an infinite distance.

    1. $\mathcal{A} \gets$ the unit normals of the edges of $P$ and $P_k$

    1. **for** $\mathbf{n} \in \mathcal{A}$

        1. $[a_{\min}, a_{\max}] \gets$ the range of the projections of the vertices of $P$ onto $\mathbf{n}$

        1. $[b_{\min}, b_{\max}] \gets$ the range of the projections of the vertices of $P_k$ onto $\mathbf{n}$

        1. $g_{\mathbf{n}} \gets \max(b_{\min} - a_{\max},\; a_{\min} - b_{\max})$

            The gap $g_{\mathbf{n}}$ is positive when the axis $\mathbf{n}$ separates the polygons. Otherwise, the gap is the negative overlap of the projections.

    1. $d_k \gets \max_{\mathbf{n} \in \mathcal{A}} g_{\mathbf{n}}$

        For overlapping polygons, $d_k$ is the negative of the penetration depth, which is the length of the shortest translation that separates the polygons. The distance between separated polygons can be larger than $d_k$, and is equal to $d_k$ when the closest point of one polygon lies between the vertices of an edge of the other polygon.

1. $d \gets \min_k d_k$

1. **return** $d$

Input

- $P$ is the polygon of the ego vehicle at the position and heading of the ego vehicle.
- $P_k$ is the polygon of obstacle $k$ at the sampled position and heading of the obstacle.

Output

- $d$ is the smallest SAT distance between the ego vehicle and an obstacle.

///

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
