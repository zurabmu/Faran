---
status: draft
---

# Halton Spline Sampler

The Halton spline sampler draws quasi-random perturbations that change smoothly over time. A Halton sequence[@Halton1960] gives uniform samples with low discrepancy, with one dimension for each control input at each spline knot. The uniform samples are mapped to Gaussian samples with the inverse normal CDF and then interpolated over the time horizon with natural cubic splines. STORM[@Bhardwaj2022] samples in a similar way.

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
