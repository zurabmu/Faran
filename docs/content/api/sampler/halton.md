---
status: draft
---

# Halton Spline Sampler

The Halton spline sampler draws quasi-random perturbations that change smoothly over time. A Halton sequence[@Halton1960] gives uniform samples with low discrepancy, with one dimension for each control input at each spline knot. The uniform samples are mapped to Gaussian samples with the inverse normal CDF and then interpolated over the time horizon with cubic splines. STORM[@Bhardwaj2022] samples in a similar way. Algorithm [](#algorithm-halton-spline) shows how the sampler draws the control sequences of one planner step.

/// algorithm | algorithm-halton-spline
    name: Halton spline sampling

1. $t_1, \dots, t_K \gets$ $K$ evenly spaced knot times from $0$ to $T - 1$

1. **for** $m = 1, \dots, M$

    1. $\mathbf{h}^{(m)} \gets$ point $i_0 + m - 1$ of the scrambled Halton sequence in $[0, 1]^{K D_u}$ {NumPy}

        Each point has one dimension for each control input at each knot.

    1. $\mathbf{h}^{(m)} \gets$ point $i_0 + m - 1$ of the Halton sequence in $[0, 1]^{K D_u}$ {JAX}

        Each point has one dimension for each control input at each knot.

    1. $\mathbf{g}^{(m)} \gets \Phi^{-1}(\mathbf{h}^{(m)})$

        The inverse normal CDF $\Phi^{-1}$ maps each uniform sample to a sample of the standard normal distribution. The uniform samples are first clipped away from 0 and 1, where $\Phi^{-1}$ is infinite.

    1. **for** $d = 1, \dots, D_u$

        1. $s \gets$ the not-a-knot cubic spline through the knots $(t_k, g^{(m)}_{k,d})$ for $k = 1, \dots, K$ {NumPy}

            The third derivative of a not-a-knot spline is continuous at the second knot and at the second to last knot.

        1. $s \gets$ the natural cubic spline through the knots $(t_k, g^{(m)}_{k,d})$ for $k = 1, \dots, K$ {JAX}

            The second derivative of a natural spline is zero at the first and the last knot.

        1. $\epsilon^{(m)}_{t,d} \gets s(t)$ for $t = 0, \dots, T - 1$

    1. $\mathbf{u}^{(m)} \gets \mathbf{u} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}^{(m)}$

        The perturbation of each control input is scaled by the standard deviation of the control input.

1. $i_0 \gets i_0 + M$

    The next planner step continues the Halton sequence after the points of the current step.

1. **return** $\mathbf{u}^{(1)}, \dots, \mathbf{u}^{(M)}$

Input

- $\mathbf{u}$ is the nominal sequence.
- $T$ is the length of the nominal sequence.
- $M$ is the rollout count.
- $K$ is the knot count.
- $D_u$ is the dimension of the control input.
- $\boldsymbol{\sigma}$ is the standard deviation of each control input.
- $i_0$ is the index of the next point of the Halton sequence.

Output

- $\mathbf{u}^{(m)}$ is the control sequence of rollout $m$.
- $i_0$ is the index of the first point of the Halton sequence in the next planner step.

///

/// live | Halton spline rollouts
    still: true

```python
--8<-- "docs/snippets/halton.py"
```

///

/// backends

::: faran.samplers.halton.basic.NumPyHaltonSplineSampler
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

::: faran.samplers.halton.accelerated.JaxHaltonSplineSampler
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

///

\bibliography
