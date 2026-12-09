---
reading_time: true
---

# Model Predictive Contouring Control

Model Predictive Contouring Control (MPCC) is an MPC formulation for path following[@Lam2010][@Liniger2015]. MPCC introduces a virtual path parameter $\phi$, which moves along the reference path independently of the vehicle, and splits the tracking error into the contouring error and the lag error of equation [](#equation-tracking-errors).

/// equation | equation-tracking-errors

$$
\begin{aligned}
e_c &= \sin(\theta_\phi)(x - x_\phi) - \cos(\theta_\phi)(y - y_\phi) \\
e_l &= -\cos(\theta_\phi)(x - x_\phi) - \sin(\theta_\phi)(y - y_\phi)
\end{aligned}
$$

- $e_c$ is the contouring error, the perpendicular (lateral) distance to the reference point.
- $e_l$ is the lag error, the longitudinal distance to the reference point.
- $(x, y)$ is the vehicle position.
- $(x_\phi, y_\phi)$ is the reference point along the path at $\phi$.
- $\theta_\phi$ is the reference heading at that point.

///

The paths in Faran can be queried by arc length, so the errors of equation [](#equation-tracking-errors) are simple to compute. The [path API reference](../../api/path/index.md#path) describes the queries.

A progress cost rewards moving $\phi$ forward, while the contouring and lag costs penalize the distance between the vehicle and the reference point.

## Augmented State

MPCC adds a virtual state to the physical state:

|                   | Variables         | Meaning                                 |
|-------------------|-------------------|-----------------------------------------|
| Physical state    | $x, y, \theta, v$ | Vehicle pose and speed                  |
| Virtual state     | $\phi$            | Arc length traveled along the reference |
| Physical controls | $a, \delta$       | Acceleration, steering                  |
| Virtual control   | $\dot\phi$        | Path velocity                           |

The physical and the virtual dynamics are simulated together. The `mppi.mpcc` factory combines the physical and the virtual model into one augmented model.

## Cost Balance

The weights of the three [tracking costs](../../api/costs/tracking.md) set how closely and how fast the vehicle follows the path:

- A high contouring weight keeps the vehicle close to the path in the lateral direction.
- A high lag weight keeps the vehicle close to the reference point along the path.
- A high progress weight makes the vehicle move along the path faster, and the vehicle may cut corners.

## API Reference

The [MPPI API reference](../../api/mppi/index.md) describes the signature and the options of the `mppi.mpcc` factory.

\bibliography
