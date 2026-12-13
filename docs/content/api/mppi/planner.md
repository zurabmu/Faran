---
status: draft
---

# Planner Factories

This page shows the classes of the [MPPI](index.md) planner and the `create` method of each class. The [MPPI page](index.md) describes the algorithm and the configuration levels.

/// backends

::: faran.mppi.basic.NumPyMppi
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - step

::: faran.mppi.accelerated.JaxMppi
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - step

///

## MPCC Factory

/// backends

::: faran.mpcc.basic.NumPyMpccMppi
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.mpcc.accelerated.JaxMpccMppi
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Augmented Factory

/// backends

::: faran.states.augmented.mppi.basic.NumPyAugmentedMppi
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.states.augmented.mppi.accelerated.JaxAugmentedMppi
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## MPCC Configuration

/// backends

::: faran.mpcc.basic.NumPyMpccWeightConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: false

::: faran.mpcc.accelerated.JaxMpccWeightConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: false

///

/// backends

::: faran.mpcc.basic.NumPyMpccVirtualStateConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: false

::: faran.mpcc.accelerated.JaxMpccVirtualStateConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: false

///

## Supporting Types

### Control

::: faran.types.Control
    options:
      show_root_heading: true
      heading_level: 4

### Temperature

::: faran.types.TemperatureProvider
    options:
      show_root_heading: true
      heading_level: 4

::: faran.types.JaxTemperatureProvider
    options:
      show_root_heading: true
      heading_level: 4

/// backends

::: faran.mppi.basic.NumPyConstantTemperature
    options:
      show_root_heading: true
      heading_level: 4

::: faran.mppi.accelerated.JaxConstantTemperature
    options:
      show_root_heading: true
      heading_level: 4

///

### Update Functions

::: faran.mppi.common.UseOptimalControlUpdate
    options:
      show_root_heading: true
      heading_level: 4

::: faran.mppi.common.NoFilter
    options:
      show_root_heading: true
      heading_level: 4
