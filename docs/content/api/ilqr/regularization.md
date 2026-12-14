---
status: draft
---

# Regularization

The regularization $\mu$ is changed after the line search in stage 4 of each [iLQR iteration](index.md#algorithm), and after a failed backward pass.

The adaptive regularization changes $\mu$ with the schedule of Tassa, Erez and Todorov[@Tassa2012], and the default minimum and factor are the values from the same paper. As in the iLQG code of Tassa[@Tassa2015], $\mu$ is decreased after an accepted line search and increased after a rejected one, and the default maximum is the maximum of that code.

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

\bibliography
