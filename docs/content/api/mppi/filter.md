---
status: draft
---

# Filters

A filter is applied to the optimal control sequence, which the [MPPI](index.md) planner computes as a weighted average of the sampled control sequences. Applying the filter is the $\text{filter}(\cdot)$ operation of the MPPI algorithm.

## Savitzky-Golay Filter

The Savitzky-Golay filter fits a polynomial of low degree to each window of the optimal control sequence by least squares[@Savitzky1964][@Williams2018]. The value of the fitted polynomial at the center of the window is the smoothed value.

For a window of $2w + 1$ time steps and a polynomial of degree $p$, equation [](#equation-savitzky-golay) shows the smoothed value at time step $t$.

/// equation | equation-savitzky-golay

$$
\hat{y}_t = \sum_{j=-w}^{w} c_j \, y_{t+j}
$$

- $\hat{y}_t$ is the smoothed value at time step $t$.
- $y_{t+j}$ is the unsmoothed value at time step $t + j$.
- $c_j$ are the convolution coefficients, which depend only on $w$ and $p$ and are computed once.

///

/// live | Savitzky-Golay filter

```python
--8<-- "docs/snippets/savgol.py"
```

///

Pass the filter to any [MPPI factory](index.md) as `filter_function`.

/// backends

::: faran.mppi.savgol.basic.NumPySavGolFilter
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.mppi.savgol.accelerated.JaxSavGolFilter
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## No Filter

The planner uses `NoFilter` when no `filter_function` is passed.

::: faran.mppi.common.NoFilter
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
