---
status: draft
---

# Risk Metrics

A risk metric reduces the sampled collision costs of a rollout at a time step to a single value. Most risk metrics give more weight to rare high costs than the mean does[@Majumdar2020]. The `metric` parameter of the [collision cost](safety.md#collision-cost) takes a risk metric.

## Available Metrics

The sampled costs $J$ of a rollout are the collision costs of the rollout for `sample_count` samples of the obstacle states, which each metric draws from the sampler of the collision cost.

### Expected Value

The expected value in equation [](#equation-expected-value) is the risk-neutral baseline. Like the collision cost without a risk metric, the expected value gives no extra weight to high costs.

/// equation | equation-expected-value

$$
\rho(J) = \mathbb{E}[J]
$$

- $\rho$ is the risk of the sampled costs.
- $J$ is the sampled collision cost.

///

```python
from faran.numpy import risk

metric = risk.expected_value(sample_count=50)
```

### Mean-Variance

The mean-variance metric adds the weighted variance of the sampled costs to the mean of the sampled costs, as in mean-variance portfolio selection[@Markowitz1952]. With $\gamma = 0$, equation [](#equation-mean-variance) reduces to the expected value, and a positive $\gamma$ penalizes the variance of the costs.

/// equation | equation-mean-variance

$$
\rho(J) = \mathbb{E}[J] + \gamma \, \operatorname{Var}[J]
$$

- $\gamma$ is the variance weight, `gamma`.

///

```python
metric = risk.mean_variance(gamma=1.0, sample_count=50)
```

### Value at Risk

Equation [](#equation-value-at-risk) defines the value at risk as the $\alpha$-quantile of the cost distribution[@Duffie1997].

/// equation | equation-value-at-risk

$$
\operatorname{VaR}_\alpha(J) = \inf\{c : P(J \leq c) \geq \alpha\}
$$

- $\alpha$ is the confidence level, `alpha`.
- $c$ is a cost threshold.

///

```python
metric = risk.var(alpha=0.95, sample_count=50)
```

### Conditional Value at Risk

The conditional value at risk (CVaR) in equation [](#equation-conditional-value-at-risk) is the expected cost in the worst $(1 - \alpha)$ fraction of the samples[@Rockafellar2000]. CVaR satisfies the axioms that Majumdar and Pavone propose for assessing risk in robotics[@Majumdar2020] and has been used with MPPI for obstacle avoidance[@Yin2023]. For safety-critical planning, CVaR is therefore a good default.

/// equation | equation-conditional-value-at-risk

$$
\operatorname{CVaR}_\alpha(J) = \mathbb{E}\bigl[J \mid J \geq \operatorname{VaR}_\alpha(J)\bigr]
$$

- $\operatorname{VaR}_\alpha$ is the value at risk from equation [](#equation-value-at-risk).
- $\alpha$ is the confidence level, `alpha`.

///

```python
metric = risk.cvar(alpha=0.95, sample_count=50)
```

### Entropic Risk

The entropic risk measure[@Follmer2002] is given by equation [](#equation-entropic-risk). A positive $\theta$ makes the metric risk-averse, and a larger $\theta$ gives more weight to the tail of the cost distribution.

/// equation | equation-entropic-risk

$$
\rho_\theta(J) = \frac{1}{\theta}\ln\!\bigl(\mathbb{E}[e^{\theta J}]\bigr)
$$

- $\theta$ is the risk aversion, `theta`.

///

```python
metric = risk.entropic_risk(theta=1.0, sample_count=50)
```

### No Metric

Without a risk metric, the collision cost is evaluated for a single sample of the obstacle states. The collision cost uses `risk.none()` when no `metric` is given.

```python
metric = risk.none()
```

## Usage

```python
from faran.numpy import costs, risk
import numpy as np

collision = costs.safety.collision(
    obstacle_states=provider,
    sampler=obstacle_sampler,
    distance=distance_extractor,
    distance_threshold=np.array([0.5, 0.5, 0.5]),
    weight=1500.0,
    metric=risk.cvar(alpha=0.95, sample_count=50),
)
```

::: faran.costs.risk.base.RisKitRiskMetric
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

\bibliography
