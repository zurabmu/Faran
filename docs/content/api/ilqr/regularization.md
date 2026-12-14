---
status: draft
---

# Regularization

The regularization $\mu$ is changed after the line search in stage 4 of each [iLQR iteration](index.md#algorithm), and after a failed backward pass.

## Regularization Protocol

/// backends

::: faran.types.NumPyIlqrRegularization
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxIlqrRegularization
    options:
      show_root_heading: true
      heading_level: 3

///

## Adaptive Regularization

/// backends

::: faran.ilqr.basic.NumPyAdaptiveRegularization
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.ilqr.accelerated.JaxAdaptiveRegularization
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///
