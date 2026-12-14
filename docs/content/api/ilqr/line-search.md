---
status: draft
---

# Line Search

The line search selects the step size $\alpha$ in stage 3 of each [iLQR iteration](index.md#algorithm). The expected cost reduction of a step size is computed with the formula of Tassa, Erez and Todorov[@Tassa2012].

## Line Search Protocol

/// backends

::: faran.types.NumPyIlqrLineSearch
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxIlqrLineSearch
    options:
      show_root_heading: true
      heading_level: 3

///

/// backends

::: faran.types.NumPyIlqrSearchDirection
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxIlqrSearchDirection
    options:
      show_root_heading: true
      heading_level: 3

///

/// backends

::: faran.types.NumPyIlqrStepSizeSelection
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.JaxIlqrStepSizeSelection
    options:
      show_root_heading: true
      heading_level: 3

///

## Parallel Line Search

The parallel line search is taken from the iLQG code of Tassa[@Tassa2015].

/// backends

::: faran.ilqr.basic.NumPyParallelLineSearch
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.ilqr.accelerated.JaxParallelLineSearch
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

\bibliography
