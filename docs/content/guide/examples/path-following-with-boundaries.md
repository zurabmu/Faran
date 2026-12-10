---
reading_time: true
status: draft
---

# Path Following with Boundaries

This example extends [Getting Started](../getting-started.md) with a corridor of fixed width that the vehicle has to stay in. A [boundary cost](../../api/costs/safety.md#boundary-cost) penalizes the vehicle for coming close to the edges of the corridor, and a [control smoothing cost](../../api/costs/comfort.md) penalizes the abrupt corrections that the corridor can cause.

## Setup

The reference path has sharp turns instead of the S-curve of Getting Started. The exact shape does not matter, but the effect of the corridor is easier to see where the planner could cut corners.

The example adds three components. The two new costs are passed in the `costs` parameter of `mppi.mpcc()`, in addition to the contouring, lag and progress costs that `mppi.mpcc()` creates:

```python
--8<-- "docs/examples/02_path_following_with_boundaries.py:setup"
```

| Component                              | What the component does                                                             |
|----------------------------------------|-------------------------------------------------------------------------------------|
| `boundary.fixed_width(...)`            | Defines a corridor with a fixed width on each side of the reference path            |
| `costs.comfort.control_smoothing(...)` | Penalizes abrupt changes of the control inputs, including the virtual control input |
| `costs.safety.boundary(...)`           | Penalizes rollouts that come closer to the corridor edge than `distance_threshold`  |

Each cost in the `costs` tuple is evaluated for every MPPI rollout and added to the total cost. The boundary cost is zero while the vehicle is farther from the edge than `distance_threshold`. Close to the edge, the boundary cost is larger than the other costs, because of the high `weight` of 1000. The corridor can cause abrupt steering corrections that the [Savitzky-Golay filter](../../api/mppi/filter.md#savitzky-golay-filter) does not fully smooth out, which is why the example adds the smoothing cost. Of the smoothing weights 5, 20 and 5, the weight 20 of the steering input is the highest, because oscillations of the steering are the most visible.

The model, the sampler, the filter and the MPCC weights are the same as in [Getting Started](../getting-started.md).

## Simulation Loop

The loop body is the same as in [Getting Started](../getting-started.md), because the setup already added the boundary cost to the cost function of the planner:

```python
--8<-- "docs/examples/02_path_following_with_boundaries.py:loop"
```

To run the example, call `create` and `run`:

```python
planner, augmented_model, registry, error_metric, corridor = create()
result = run(planner, augmented_model, registry, error_metric, corridor)
```

## Result

```python
--8<-- "docs/examples/02_path_following_with_boundaries.py:visualize"
```

```python
import asyncio

asyncio.run(visualize(result))
```

The visualization shows the reference path and the corridor:

/// replay | Path following with boundaries
    recording: doc-path-following-with-boundary
    notebook: 02_path_following_with_boundaries

```python title="02_path_following_with_boundaries.py"
--8<-- "docs/examples/02_path_following_with_boundaries.py"
```

///

## Next Steps

- **[Collision Avoidance](collision-avoidance.md)**: Add static obstacles that the planner has to drive around.
- **[Boundary Cost](../../api/costs/safety.md#boundary-cost)**: The API reference of the boundary cost.
