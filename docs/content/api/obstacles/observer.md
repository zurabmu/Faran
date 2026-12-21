---
status: draft
---

# Observers

## Noisy Obstacle State Observer

With a noisy observer, you can test how well a state estimator handles noisy observations.

### Usage

```python
from faran.numpy import obstacles, types, extract
from numtypes import array

observer = obstacles.observer.noisy(
    provider,
    to_states=types.planar_obstacle_poses_for_time_step.wrap,
    sigma=array([0.1, 0.1, 0.05], shape=(3,)),
    seed=44,
)
```

::: faran.obstacles.observer.common.NoisyObstacleStateObserver
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - decorate
        - observe

## ID Assignment

### Hungarian Algorithm

With the Hungarian algorithm[@Kuhn1955][@Munkres1957], an obstacle is assigned the same ID in every observation. Algorithm [](#algorithm-id-assignment) shows how the IDs of the obstacles in a new observation are assigned.

/// algorithm | algorithm-id-assignment
    name: Obstacle ID assignment

1. **if** no obstacle of the history has a position at the last time step

    1. **return** a new ID for each observed obstacle

1. **for** each observed obstacle $i$ and each obstacle $j$ of the history with a position at the last time step

    1. $C_{ij} \gets \lVert \mathbf{p}_i - \bar{\mathbf{p}}_j \rVert$

    1. **if** $C_{ij} > c$ **or** $\Delta\theta_{ij} > c_\theta$

        $\Delta\theta_{ij}$ is the smallest angle between the orientations $\theta_i$ and $\bar{\theta}_j$. The orientations are compared only when an orientation extractor is given.

        1. $C_{ij} \gets C_{\max}$

            $C_{\max}$ is a cost larger than the cost of every pair within the cutoffs.

1. $\mathcal{P} \gets \operatorname{hungarian}(C)$

    The Hungarian algorithm pairs observed obstacles with obstacles of the history, so that each obstacle is in at most one pair and the sum of the costs of the pairs is minimal.

1. **for** each pair $(i, j) \in \mathcal{P}$ with $C_{ij} < C_{\max}$

    1. $\operatorname{id}_i \gets \overline{\operatorname{id}}_j$

1. give each observed obstacle without an ID a new ID

    New IDs are counted up from `start_id`.

1. **return** $\operatorname{id}_i$ for each observed obstacle $i$

Input

- $\mathbf{p}_i$ is the position of observed obstacle $i$.
- $\theta_i$ is the orientation of observed obstacle $i$.
- $\bar{\mathbf{p}}_j$ is the position of obstacle $j$ of the history at the last time step.
- $\bar{\theta}_j$ is the orientation of obstacle $j$ of the history at the last time step.
- $\overline{\operatorname{id}}_j$ is the ID of obstacle $j$ of the history.
- $c$ is the largest distance between matching positions, `cutoff`.
- $c_\theta$ is the largest angle between matching orientations, `orientation_cutoff`.

Output

- $\operatorname{id}_i$ is the ID of observed obstacle $i$.

///

### Usage

```python
id_assignment = obstacles.id_assignment.hungarian(
    position_extractor=extract.planar.obstacle_positions(),
    cutoff=5.0,
)
```

/// backends

::: faran.obstacles.assignment.basic.NumPyHungarianObstacleIdAssignment
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.obstacles.assignment.accelerated.JaxHungarianObstacleIdAssignment
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

### ID Assignment Protocol

::: faran.types.ObstacleIdAssignment
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
