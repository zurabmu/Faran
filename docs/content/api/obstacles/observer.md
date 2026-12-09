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

With the Hungarian algorithm[@Kuhn1955][@Munkres1957], an obstacle is assigned the same ID in every observation.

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
