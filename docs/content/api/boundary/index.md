---
status: draft
---

# boundary

A boundary computes the signed distance of each rollout state to the edges of the drivable corridor around a reference [path](../path/index.md). The [boundary cost](../costs/safety.md#boundary-cost) penalizes rollouts by the signed distances.

## Distance Convention

The distances to a boundary follow the [signed distance convention](../index.md#conventions) of the API.

## Available Corridors

| Corridor | Description | Factory |
|----------|-------------|---------|
| [Fixed-Width](corridors.md#fixed-width-boundary) | Constant left and right widths | `boundary.fixed_width(...)` |
| [Piecewise Fixed-Width](corridors.md#piecewise-fixed-width-boundary) | Widths that change at breakpoints along the path | `boundary.piecewise_fixed_width(...)` |

## Protocols

::: faran.types.BoundaryDistanceExtractor
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.ExplicitBoundary
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - left
        - right

## Width Types

::: faran.types.BoundaryWidths
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.BoundaryWidthsDescription
    options:
      show_root_heading: true
      heading_level: 3
