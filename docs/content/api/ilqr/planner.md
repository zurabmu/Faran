---
status: draft
---

# Planner Factories

This page shows the classes of the [iLQR](index.md) planner and the `create` method of each class. The [iLQR page](index.md) describes the algorithm.

/// backends

::: faran.ilqr.basic.NumPyIlqr
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - step

::: faran.ilqr.accelerated.JaxIlqr
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - step

///

## Control

::: faran.types.IlqrControl
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.IlqrDebugData
    options:
      show_root_heading: true
      heading_level: 3
