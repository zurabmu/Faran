---
reading_time: true
---

# Model Predictive Control

Model Predictive Control (MPC) is a widely used control method based on optimization[@Camacho2004]. Instead of solving the whole control problem once, MPC solves a smaller optimization problem at each time step. For a car, MPC does not plan the whole drive to a destination in advance, but plans how to take the next turn. At each step, MPC finds an optimal sequence of control inputs over a finite time horizon, applies the first part of the sequence, and plans again at the next step with updated information about the state of the system and the environment.

Given the current state $x_0$, MPC solves the constrained optimization problem in equation [](#equation-mpc) over a horizon of $T$ steps.

/// equation | equation-mpc

$$
\begin{gathered}
\min_{u_0, \dots, u_{T-1}} \; \sum_{t=0}^{T-1} \ell(x_t, u_t) + V(x_T) \\
\text{s.t.} \quad x_{t+1} = f(x_t, u_t), \quad u_t \in \mathcal{U} \quad \forall \, t \in [0, T{-}1]
\end{gathered}
$$

- $f$ is the dynamics model.
- $\ell$ is the stage cost function.
- $V$ is the terminal cost function.
- $\mathcal{U}$ is the input constraint set.

///

!!! note "$J$ vs $\ell$ and $V$"

    The cost functions of Faran do not separate the stage and terminal costs of equation [](#equation-mpc). A single cost function $J$ takes the whole trajectory and control sequence.

!!! note "Mathematical formulation"

    Equation [](#equation-mpc) is one simplified formulation of a discrete-time MPC problem over a finite horizon.

The live snippet "Planning horizon" runs the planner from the [Getting Started](../getting-started.md) example on a shorter path, with a horizon of `HORIZON` steps, and plays the result. Change `HORIZON` and run the snippet again to see how far ahead the plan reaches.

/// live | Planning horizon

```python
--8<-- "docs/snippets/horizon.py"
```

///

Because the optimization problem is solved again at each step, MPC adapts to changes in the environment or in the state of the system. MPC also accounts for errors, such as model mismatch or tracking errors[@Mayne2000].

## Solving MPC Problems

Many algorithms solve the MPC optimization problem. Broadly, the algorithms are either **gradient-based** or **sampling-based**:

| Approach       | Optimization                | Requirements                     |
|----------------|-----------------------------|----------------------------------|
| Gradient-based | Nonlinear programming (NLP) | Differentiable dynamics and cost |
| Sampling-based | Monte Carlo evaluation      | Forward simulation only          |

**Gradient-based** methods, such as iLQR[@Li2004][@Tassa2012] and SQP[@Nocedal2006], use derivatives to compute locally optimal trajectories. **Sampling-based** methods, such as [MPPI](../../api/mppi/index.md#mppi), simulate many candidate trajectories and average the candidates, with weights that depend on the cost of each candidate. Sampling-based methods can handle costs and dynamics that are not differentiable, and are easier to parallelize on GPUs and other accelerators[@Williams2017].

/// live | Rollouts while driving

```python
--8<-- "docs/snippets/rollouts.py"
```

///

The live snippet "Rollouts while driving" runs the planner from the [Getting Started](../getting-started.md) example on a shorter path, with a temperature of `TEMPERATURE`. At each step, the thin lines are the rollouts that the sampler drew around the nominal control sequence and that the bicycle model simulated. Rollouts with a weight above average are orange, and the chart counts the orange rollouts at each step. MPPI weights every rollout by $\exp(-(J - J_{\min}) / \lambda)$ and averages the sampled controls with these weights[@Williams2018]. At the temperature $\lambda = 50$ that the snippet starts with, a few rollouts get almost all of the weight. With a higher temperature, MPPI averages over more rollouts, and the plan is smoother but less precise.

\bibliography
