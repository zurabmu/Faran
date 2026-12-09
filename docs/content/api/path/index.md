---
status: draft
---

# path

A reference path is parameterized by the arc length $\phi \in [0, L]$, where $L$ is the path length that you specify. A query at $\phi$ returns the position $(x_\phi, y_\phi)$ and the heading $\theta_\phi$ of the path.

## Available Paths

| Path | Description | Factory |
|------|-------------|---------|
| [Waypoints](waypoints.md) | Cubic spline through 2D waypoints | `path.waypoints(...)` |
| [Line](line.md) | Straight segment between two endpoints | `path.line(...)` |

## Properties

The [Path Protocol](#path-protocol) section describes the properties of every path.

## Querying

```python
ref_points = reference.query(path_parameters)
ref_points.x()        # shape: (T, M)
ref_points.y()        # shape: (T, M)
ref_points.heading()  # shape: (T, M)
```

## Cyclic Paths

To follow a cyclic path, enable periodicity in the MPCC configuration, as [MPCC](../../guide/concepts/mpcc.md) describes.

## Path Protocol

::: faran.types.Path
    options:
      show_root_heading: true
      heading_level: 3
