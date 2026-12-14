---
status: draft
---

# Collector Components

## CollectorRegistry

The data of a registry is computed again after any of the collectors collects new data.

```python
from faran.numpy import collectors

registry = collectors.registry(state_collector, obstacle_collector)
data = registry.data()
later = registry.data(start_step=40)
```

::: faran.collectors.registry.CollectorRegistry
    options:
      show_root_heading: true
      heading_level: 3

## Collector Protocol

::: faran.collectors.registry.Collector
    options:
      show_root_heading: true
      heading_level: 3

## Data Access

::: faran.collectors.access
    options:
      show_root_heading: true
      heading_level: 3

## Warning and Error Types

::: faran.collectors.NoCollectedDataWarning
    options:
      show_root_heading: true
      heading_level: 3

::: faran.collectors.DiscardedStepsError
    options:
      show_root_heading: true
      heading_level: 3
