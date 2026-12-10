---
status: draft
---

# Samplers

A sampler draws the batch of perturbations $\{\boldsymbol{\epsilon}^{(m)}\}_{m=1}^{M}$ of the control inputs that the [MPPI planner](../mppi/index.md) evaluates at each iteration.

| Sampler | Temporal Structure | Sequence Type |
|---------|-------------------|---------------|
| [Gaussian](gaussian.md) | Independent at each time step | Pseudo-random |
| [Halton Spline](halton.md) | Correlated through cubic splines | Quasi-random (low discrepancy)[@Halton1960] |

A [clipped sampler](clipped.md) keeps the samples of another sampler within the limits of each input.

## Sampler Protocol

::: faran.types.Sampler
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
