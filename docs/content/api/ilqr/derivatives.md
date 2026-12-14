---
status: draft
---

# Derivatives

A derivative provider computes the derivatives with which the transition function and the cost are approximated in stage 1 of each [iLQR iteration](index.md#algorithm).

## Derivative Provider

/// backends

::: faran.types.NumPyIlqrDerivativeProvider
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxIlqrDerivativeProvider
    options:
      show_root_heading: true
      heading_level: 3

///

/// backends

::: faran.types.NumPyIlqrDerivatives
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxIlqrDerivatives
    options:
      show_root_heading: true
      heading_level: 3

///

## Central Differences

For the first derivatives, the step of each central difference is chosen so that the truncation error of the difference and the rounding error of the function values are balanced[@Nocedal2006].

::: faran.ilqr.basic.NumPyCentralDifferences
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

## Automatic Differentiation

::: faran.ilqr.accelerated.JaxAutomaticDifferentiation
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

\bibliography
