---
status: draft
---

# Gaussian Sampler

The Gaussian sampler draws the perturbations at each time step independently, as the original MPPI[@Williams2017] does. Equation [](#equation-gaussian-perturbation) gives the distribution of the perturbations.

/// equation | equation-gaussian-perturbation

$$
\boldsymbol{\epsilon}_t^{(m)} \sim \mathcal{N}(\mathbf{0},\, \operatorname{diag}(\boldsymbol{\sigma}^2))
$$

- $\boldsymbol{\epsilon}_t^{(m)}$ is the perturbation of rollout $m$ at time step $t$.
- $\boldsymbol{\sigma}$ is the per-dimension standard deviation.

///

/// live | Gaussian rollouts
    still: true

```python
--8<-- "docs/snippets/gaussian.py"
```

///

/// backends

::: faran.samplers.gaussian.basic.NumPyGaussianSampler
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

::: faran.samplers.gaussian.accelerated.JaxGaussianSampler
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

///

\bibliography
