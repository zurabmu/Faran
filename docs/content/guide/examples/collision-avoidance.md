---
reading_time: true
status: draft
---

# Collision Avoidance

This example places static obstacles along the path. The example adds [collision geometry made of circles](../../api/obstacles/index.md#circle-to-circle) and a [collision cost](../../api/costs/safety.md#collision-cost), so that the planner drives around the obstacles and stays inside the corridor from [Path Following with Boundaries](path-following-with-boundaries.md).

## Reference Path

The reference path is longer than in the previous examples (`path_length=70.0` instead of `50.0`), so that the planner has room to drive around the obstacles:

```python
--8<-- "docs/examples/03_collision_avoidance.py:reference"
```

## Setup

```python
--8<-- "docs/examples/03_collision_avoidance.py:setup"
```

Compared to [Path Following with Boundaries](path-following-with-boundaries.md), the example adds these components:

| Component                                   | What the component does                                                                                                                                                  |
|---------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `create_obstacles.static(...)`              | Places obstacles at fixed positions, with fixed headings                                                                                                                 |
| `predictor.curvilinear(...)`                | Predicts the motion of the obstacles over the planning horizon, with a bicycle model of the obstacles and a [finite-difference estimator](../../api/estimation/index.md) |
| `create_obstacles.provider.predicting(...)` | Passes the history of observations to the predictor, and keeps the ID of each obstacle across time steps with [Hungarian assignment](../../api/obstacles/index.md)       |
| `Circles(...)`                              | Defines overlapping circles that approximate the shape of a vehicle                                                                                                      |
| `distance.circles(...)`                     | Computes the [signed distance](../../api/obstacles/index.md#circle-to-circle) between the circles of the ego vehicle and the circles of each obstacle                    |
| `costs.safety.collision(...)`               | Penalizes rollouts in which a signed distance falls below `distance_threshold`                                                                                           |

The example uses the same circles for the ego vehicle and for each obstacle. The collision cost samples obstacle poses from the distribution that the predictor returns, and computes the smallest signed distance between the circles of the ego vehicle and the circles of the sampled obstacles.

Some other settings differ from the previous example because of the obstacles:

- The corridor is 3.0 m wide on each side instead of 1.5 m, so that the planner has room to swerve.
- The sampler draws 512 rollouts instead of 256, because more rollouts give a better estimate of the costs when the planner has to choose between narrow gaps.
- The lower velocity limit of the virtual state is 1.0 instead of 0.0, so that the planner does not stop in front of an obstacle instead of driving around the obstacle.

The extractors in `extract.planar` read the positions and headings of planar poses for the predictor, the ID assignment and the distance function, as `position_extractor` does in the earlier examples.

## Simulation Loop

Compared to the previous examples, the loop has one addition: the obstacle observer passes the obstacle states of each simulator step to the obstacle provider.

```python
--8<-- "docs/examples/03_collision_avoidance.py:loop"
```

Even static obstacles have to be observed, because the predictor needs the observations to build an internal state. In a real system, the observations come from a perception pipeline instead of a simulator.

To run the example, call `create` and `run`:

```python
components = create()
result = run(*components)
```

## Result

```python
--8<-- "docs/examples/03_collision_avoidance.py:visualize"
```

```python
import asyncio

asyncio.run(visualize(result))
```

The visualization shows the obstacles along the reference path, and the corridor on each side of the path:

/// replay | Collision avoidance
    recording: doc-static-obstacles
    notebook: 03_collision_avoidance

```python title="03_collision_avoidance.py"
--8<-- "docs/examples/03_collision_avoidance.py"
```

///

## Next Steps

- **[Collision Avoidance with Uncertainty](collision-avoidance-with-uncertainty.md)**: Avoid collisions with moving obstacles whose predictions are uncertain, using a risk metric.
- **[Collision Cost](../../api/costs/safety.md#collision-cost)**: The API reference of the collision cost.
- **[Obstacles](../../api/obstacles/index.md)**: Distance functions, obstacle state providers and motion predictors.
