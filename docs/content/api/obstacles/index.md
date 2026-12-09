---
status: draft
---

# obstacles

The obstacles module contains components for avoiding collisions with obstacles. When the obstacle positions are uncertain, the collision cost is evaluated for sampled obstacle poses, and a [risk metric](../costs/risk.md) reduces the sampled costs to one value.

## Pipeline

```
Observation → Distance computation → Collision cost
```

## Factory Namespace

| Factory | Description |
|---------|-------------|
| `obstacles.static(...)` | Simulator of obstacles that do not move |
| `obstacles.dynamic(...)` | Simulator of obstacles that move with constant velocity |
| `obstacles.empty()` | Simulator without obstacles |
| `obstacles.provider.predicting(...)` | Provider that observes and predicts obstacle states |
| `obstacles.sampler.gaussian(...)` | Sampler of obstacle poses from the predicted covariances |
| `obstacles.observer.noisy(...)` | Observer that adds Gaussian noise to the observed states |
| `obstacles.id_assignment.hungarian(...)` | ID assignment with the Hungarian algorithm |

## Distance Computation

The signed distance between the ego vehicle and an obstacle can be computed with different methods. A negative distance means that the ego vehicle and the obstacle overlap.

### Circle-to-Circle

The circle method represents the ego vehicle and each obstacle as a set of circles[@Tolksdorf2024]:

```python
from faran.numpy import distance, extract
from faran import Circles
from numtypes import array

distance_extractor = distance.circles(
    ego=Circles(
        origins=array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]], shape=(3, 2)),
        radii=array([0.8, 0.8, 0.8], shape=(3,)),
    ),
    obstacle=Circles(
        origins=array([[0.0, 0.0]], shape=(1, 2)),
        radii=array([1.0], shape=(1,)),
    ),
    position_extractor=extract.from_physical(extract.planar.positions()),
    heading_extractor=extract.from_physical(extract.planar.headings()),
    obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
    obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
)
```

### SAT (Separating Axis Theorem)

The SAT method represents the ego vehicle and each obstacle as a convex polygon[@Gottschalk1997]:

```python
from faran import ConvexPolygon

distance_extractor = distance.sat(
    ego=ConvexPolygon.rectangle(length=2.5, width=1.2),
    obstacle=ConvexPolygon.rectangle(length=2.5, width=1.2),
    position_extractor=extract.from_physical(extract.planar.positions()),
    heading_extractor=extract.from_physical(extract.planar.headings()),
    obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
    obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
)
```

## Collision Cost

The collision cost penalizes rollouts in which the signed distance falls below a threshold, as [Safety Costs](../costs/safety.md) describes. The metrics for uncertain obstacle positions are described in [Risk Metrics](../costs/risk.md).

```python
from faran.numpy import costs, obstacles
from numtypes import array

collision = costs.safety.collision(
    obstacle_states=provider,
    sampler=obstacles.sampler.gaussian(seed=44),
    distance=distance_extractor,
    distance_threshold=array([0.5, 0.5, 0.5], shape=(3,)),
    weight=1500.0,
)
```

## State Provider

::: faran.types.ObstacleStateProvider
    options:
      show_root_heading: true
      heading_level: 3

## Obstacle Pose Sampler

The collision cost uses the obstacle pose sampler to evaluate a [risk metric](../costs/risk.md) over sampled obstacle poses.

/// backends

::: faran.obstacles.sampler.basic.NumPyGaussianPlanarObstaclePoseSampler
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.obstacles.sampler.accelerated.JaxGaussianPlanarObstaclePoseSampler
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

\bibliography
