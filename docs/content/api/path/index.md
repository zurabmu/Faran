---
status: draft
---

# path

Reference paths parameterized by arc length $\phi \in [0, L]$, where $L$ is the user-specified path length. Querying at $\phi$ returns position $(x_\phi, y_\phi)$ and heading $\theta_\phi$.

## Available Paths

| Path | Description | Factory |
|------|-------------|---------|
| [Waypoints](waypoints.md) | Cubic-spline path through 2D waypoints | `path.waypoints(...)` |
| [Line](line.md) | Straight segment between two endpoints | `path.line(...)` |

[Pose trajectories](../trajectory/pose.md) are parameterized by time instead, and return poses with their velocities and accelerations.

## Properties

Every path has a `path_length`, a `natural_length` and an `end` point, which the [Path Protocol](#path-protocol) describes.

## Querying

```python
ref_points = reference.query(path_parameters)
ref_points.x()        # shape: (T, M)
ref_points.y()        # shape: (T, M)
ref_points.heading()  # shape: (T, M)
```

## Cyclic Paths

For looped paths, enable periodicity in the MPCC config. See [MPCC](../../guide/concepts/mpcc.md).

## Path Protocol

::: faran.types.Path
    options:
      show_root_heading: true
      heading_level: 3
