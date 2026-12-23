---
status: draft
---

# Serial Chain Model

This page describes a model of the rigid-body dynamics of a planar serial chain[@Featherstone2008]. In a serial chain, each link is attached to the previous link by a joint.

/// live | Double pendulum

```python
--8<-- "docs/snippets/serial.py"
```

///

## Chain

Link 0 is the mount, and link $k$ is the $k$-th link from the mount. Joint $k$ attaches link $k + 1$ to link $k$, so a chain with $n$ links has the joints 0 to $n - 1$.

The frame of a link is a coordinate frame that moves with the link. At joint position zero, the frame of link $k + 1$ is at the origin of joint $k$. The world frame does not move, and gravity acts along the negative y axis of the world frame.

For example, an arm with two links on a fixed mount is created with:

```python
from faran import PlanarPoint, PlanarPose
from faran.numpy import model, types

serial = model.serial
arm = serial.dynamical(
    mount=serial.mount.fixed(),
    links=[
        types.serial.link.create(
            joint=types.serial.joint.revolute(effort_limits=(-30.0, 30.0)),
            mass=1.0,
            center_of_mass=PlanarPoint.of(x=0.25),
            inertia=0.02,
        ),
        types.serial.link.create(
            joint=types.serial.joint.revolute(
                origin=PlanarPose.of(x=0.5), effort_limits=(-15.0, 15.0)
            ),
            mass=0.6,
            center_of_mass=PlanarPoint.of(x=0.2),
            inertia=0.008,
        ),
    ],
    tip=serial.tip.free(),
    gravity=9.81,
    integration_scheme=serial.integration_scheme.semi_implicit_euler(
        time=types.time(step_size=0.02), substep_count=2
    ),
)
```

/// backends

::: faran.models.serial.basic.NumPySerialModel
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - pose
        - velocity
        - energy
        - momentum
        - motion
        - joint_wrenches
        - joint_wrench
        - equilibrium_inputs
        - split
        - transition

::: faran.models.serial.accelerated.JaxSerialModel
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - pose
        - velocity
        - energy
        - momentum
        - motion
        - joint_wrenches
        - joint_wrench
        - equilibrium_inputs
        - split
        - transition

///

/// backends

::: faran.models.serial.basic.NumPySerialLink
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialLink
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.models.serial.basic.NumPySerialRevoluteJoint
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialRevoluteJoint
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.models.serial.basic.NumPySerialPrismaticJoint
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialPrismaticJoint
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## State and Control Input

The state is $\mathsf{x} = [\mathbf{q}, \dot{\mathbf{q}}]$, where $\mathbf{q} = [q_0, \dots, q_{n-1}]$ is the vector of the positions of joints 0 to $n - 1$. The control input $\mathsf{u} = [u_0, \dots, u_{n-1}]$ has one effort for each joint. Before the efforts act on the joints, the efforts are clipped to the effort limits of the joints, as equation [](#equation-serial-effort) shows.

/// equation | equation-serial-effort

$$
\tau_k = \min\left(\max\left(u_k, \tau_k^{\min}\right), \tau_k^{\max}\right)
$$

- $\tau_k$ is the effort that acts on joint $k$.
- $u_k$ is the control input of joint $k$.
- $\tau_k^{\min}$ is the lower effort limit of joint $k$.
- $\tau_k^{\max}$ is the upper effort limit of joint $k$.

///

/// backends

::: faran.models.serial.basic.NumPySerialState
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialState
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.models.serial.basic.NumPySerialControlInputSequence
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialControlInputSequence
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Dynamics

The joint accelerations $\ddot{\mathbf{q}}$ are computed by solving the equation of motion [](#equation-serial-motion).

/// equation | equation-serial-motion

$$
M(\mathbf{q}) \, \ddot{\mathbf{q}} = \boldsymbol{\tau} - \mathbf{b}(\mathbf{q}, \dot{\mathbf{q}})
$$

- $\mathbf{q}$ is the vector of joint positions.
- $\dot{\mathbf{q}}$ is the vector of joint velocities.
- $M(\mathbf{q})$ is the joint-space mass matrix.
- $\boldsymbol{\tau}$ is the vector of the joint efforts from equation [](#equation-serial-effort).
- $\mathbf{b}(\mathbf{q}, \dot{\mathbf{q}})$ is the bias effort, the effort at which the joint accelerations are zero.

///

Besides the joint positions and velocities, the bias effort depends on gravity, the tip wrench and the motion of the mount. The bias effort is computed with the recursive Newton–Euler algorithm (RNEA)[@Featherstone2008]. For the mass matrix, the composite rigid body algorithm (CRBA) is used[@Walker1982].

When the joint velocities and accelerations are zero, equation [](#equation-serial-motion) reduces to equation [](#equation-serial-equilibrium).

/// equation | equation-serial-equilibrium

$$
\boldsymbol{\tau} = \mathbf{b}(\mathbf{q}, \mathbf{0})
$$

- $\boldsymbol{\tau}$ is the vector of the joint efforts that hold the joints at rest at the joint positions $\mathbf{q}$.
- $\mathbf{b}(\mathbf{q}, \mathbf{0})$ is the bias effort at zero joint velocities.

///

[`equilibrium_inputs`](#faran.models.serial.basic.NumPySerialModel.equilibrium_inputs) returns these efforts for each time step of a horizon. On a fixed mount and with a constant tip wrench, the efforts are the same in every time step and hold the whole chain at rest, which is the static equilibrium of the chain[@Lynch2017].

### Integration Scheme

Equation [](#equation-serial-integration) shows one substep of the semi-implicit Euler method, which is also called the symplectic Euler method[@Hairer2006]. The joint efforts are the same in all substeps of a time step.

/// equation | equation-serial-integration

$$
\begin{aligned}
\dot{\mathbf{q}}_{s+1} &= \dot{\mathbf{q}}_s + h \, \ddot{\mathbf{q}}_s \\
\mathbf{q}_{s+1} &= \mathbf{q}_s + h \, \dot{\mathbf{q}}_{s+1} \\
h &= \Delta t / N
\end{aligned}
$$

- $\mathbf{q}_s$ is the vector of joint positions after $s$ substeps of a time step.
- $\dot{\mathbf{q}}_s$ is the vector of joint velocities after $s$ substeps.
- $\ddot{\mathbf{q}}_s$ is the vector of joint accelerations from equation [](#equation-serial-motion) at $\mathbf{q}_s$ and $\dot{\mathbf{q}}_s$.
- $h$ is the substep size.
- $\Delta t$ is the time step size.
- $N$ is the substep count.

///

More substeps per time step reduce the drift of the total energy $T + V$ from equation [](#equation-serial-energy).

/// backends

::: faran.models.serial.basic.NumPySerialSemiImplicitEuler
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialSemiImplicitEuler
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

### Simulation

Algorithm [](#algorithm-serial-simulation) shows how a chain is simulated over a horizon with the semi-implicit Euler method.

/// algorithm | algorithm-serial-simulation
    name: Serial chain simulation

1. $[\mathbf{q}, \dot{\mathbf{q}}] \gets \mathsf{x}_0$

1. **for** $t = 0, \dots, T - 1$

    1. $\boldsymbol{\tau} \gets$ equation [](#equation-serial-effort) $(\mathsf{u}_t)$

    1. **for** $s = 1, \dots, N$

        1. $\mathbf{b} \gets \operatorname{RNEA}(\mathbf{q}, \dot{\mathbf{q}}, \mathbf{0})$

            The RNEA computes the bias effort in two passes. The first pass computes the position, velocity and acceleration of each link from the mount to the tip, at zero joint accelerations and with the mount motion of substep $s$ of time step $t$. Gravity is included as an upward acceleration of the mount. The second pass computes the wrench on each link from the tip to the mount, starting with the tip wrench of time step $t$. The bias effort of joint $k$ is the part of the wrench on link $k + 1$ that acts along joint $k$.

        1. $M \gets \operatorname{CRBA}(\mathbf{q})$

            The CRBA sums the inertias of the links from the tip to the mount. Entry $(i, j)$ of the mass matrix is computed from the summed inertia of the links that both joint $i$ and joint $j$ move, projected onto the motions of the two joints.

        1. $\ddot{\mathbf{q}} \gets$ equation [](#equation-serial-motion) $(M, \boldsymbol{\tau}, \mathbf{b})$

        1. $\mathbf{q}, \dot{\mathbf{q}} \gets$ equation [](#equation-serial-integration) $(\mathbf{q}, \dot{\mathbf{q}}, \ddot{\mathbf{q}}, h)$

    1. $\mathsf{x}_{t+1} \gets [\mathbf{q}, \dot{\mathbf{q}}]$

1. **return** $\mathsf{x}_1, \dots, \mathsf{x}_T$

Input

- $\mathsf{x}_0$ is the initial state.
- $\mathsf{u}_t$ is the control input at time step $t$.
- $T$ is the number of time steps.
- $N$ is the substep count.
- $h$ is the substep size.

Output

- $\mathsf{x}_t$ is the state at time step $t$.

///

## Mount

The motion of a moving mount is given by a mount motion provider, such as the provider that `mount.motion.external` creates:

```python
mount_motion = serial.mount.motion.external(
    types.serial.motion.at_rest(horizon=horizon)
)
mount = serial.mount.moving(motion=mount_motion)

mount_motion.replace(motion)
```

By default, the mount motion is given at the origin of the frame of the mount. To give the mount motion at another point on the mount, pass the coordinates of the point in the frame of the mount as `point`:

```python
mount = serial.mount.moving(motion=mount_motion, point=PlanarPoint.of(x=0.6))
```

[`mount.motion.following`](#faran.models.serial.basic.NumPySerialFollowingMountMotion) creates a mount motion that follows a [pose trajectory](../trajectory/pose.md). In the example below, `start_at` starts the planning horizon at each simulation step.

```python
mount_motion = serial.mount.motion.following(
    trajectory.planar.pose.circle(
        center=PlanarPoint.of(x=0.0, y=0.0), radius=0.2, period=4.0
    ),
    horizon=horizon,
    time=time,
)
mount = serial.mount.moving(motion=mount_motion)

for step in range(step_count):
    mount_motion.start_at(step=step)
    ...
```

!!! info "Important"

    The wrench that the chain exerts on the mount does not change the mount motion.

/// backends

::: faran.models.serial.basic.NumPySerialFixedMount
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialFixedMount
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.models.serial.basic.NumPySerialMovingMount
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialMovingMount
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.models.serial.basic.NumPySerialMotion
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - at_rest

::: faran.models.serial.accelerated.JaxSerialMotion
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - at_rest

///

/// backends

::: faran.models.serial.basic.NumPySerialAccelerationSequence
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialAccelerationSequence
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

/// backends

::: faran.models.serial.basic.NumPySerialExternalMountMotion
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialExternalMountMotion
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

/// backends

::: faran.models.serial.basic.NumPySerialFollowingMountMotion
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialFollowingMountMotion
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

::: faran.types.SerialFollowingMountMotion
    options:
      show_root_heading: true
      heading_level: 3

## Tip Wrench

The tip wrench is a force and a moment that act on the last link. The force is given in the world frame. For example, the tip wrench of a load of 0.5 kg at the end of the arm is created with:

```python
weight = serial.tip.wrench.external(
    types.serial.wrench_sequence.constant(
        horizon=horizon, wrench=PlanarWrench.of(force_y=-0.5 * 9.81)
    )
)
tip_wrench = serial.tip.loaded(wrench=weight, point=PlanarPoint.of(x=0.4))
```

::: faran.types.PlanarWrench
    options:
      show_root_heading: true
      heading_level: 3

/// backends

::: faran.models.serial.basic.NumPySerialFreeTip
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialFreeTip
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

/// backends

::: faran.models.serial.basic.NumPySerialLoadedTip
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialLoadedTip
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

/// backends

::: faran.models.serial.basic.NumPySerialWrenchSequence
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - constant

::: faran.models.serial.accelerated.JaxSerialWrenchSequence
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - constant

///

/// backends

::: faran.models.serial.basic.NumPySerialExternalTipWrench
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialExternalTipWrench
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

## Quantities

Equation [](#equation-serial-energy) shows the energy and the linear momentum of the chain.

/// equation | equation-serial-energy

$$
\begin{aligned}
T &= \sum_{k=1}^{n} \tfrac{1}{2} m_k \lVert \dot{\mathbf{c}}_k \rVert^2 + \tfrac{1}{2} I_k \, \dot{\theta}_k^2 \\
V &= \sum_{k=1}^{n} m_k \, g \, c_{k,y} \\
\mathbf{p} &= \sum_{k=1}^{n} m_k \, \dot{\mathbf{c}}_k
\end{aligned}
$$

- $T$ is the kinetic energy.
- $V$ is the potential energy.
- $\mathbf{p}$ is the linear momentum.
- $n$ is the number of links.
- $m_k$ is the mass of link $k$.
- $I_k$ is the moment of inertia of link $k$ about the center of mass of the link.
- $\dot{\mathbf{c}}_k$ is the velocity of the center of mass of link $k$ in the world frame.
- $c_{k,y}$ is the y coordinate of the center of mass of link $k$ in the world frame.
- $\dot{\theta}_k$ is the angular velocity of link $k$.
- $g$ is the gravitational acceleration.

///

The [energy](../metrics/available.md#faran.metrics.energy.EnergyMetric) and [momentum](../metrics/available.md#faran.metrics.momentum.MomentumMetric) metrics report the energy and the momentum over a simulation.

For the [planar pose tracking cost](../costs/tracking.md#planar-pose-tracking-cost), `extract.serial.frame` creates an extractor of the pose and the velocity of a point on a link.

::: faran.types.SerialPointQuantity
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.SerialChainQuantity
    options:
      show_root_heading: true
      heading_level: 3

/// backends

::: faran.models.serial.basic.NumPySerialFrameExtractor
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialFrameExtractor
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Split

A chain is split into subchains at one or more joints with [`split`](#faran.models.serial.basic.NumPySerialModel.split), and each subchain is a serial chain model. At a split joint $k$, link $k$ is the last link of one subchain and the mount of the next subchain. The subchain that ends at joint $k$ has a tip wrench at the origin of joint $k$.

The tip wrench at joint $k$ is computed from the inputs of the whole chain with [`joint_wrenches`](#faran.models.serial.basic.NumPySerialModel.joint_wrenches). [`motion`](#faran.models.serial.basic.NumPySerialModel.motion) computes the motion of link $k$, which is the motion of the mount of the next subchain. To give the motion of the mount at another point on link $k$, such as the origin of joint $k$, pass the point as `mount_point`. The point has the same meaning as the `point` of a [moving mount](#mount). The combiner creates the inputs of the whole chain from the inputs of the subchains. For example, the arm is split at joint 1 with:

```python
tip_wrench = serial.tip.wrench.external(
    types.serial.wrench_sequence.constant(horizon=horizon)
)
mount_motion = serial.mount.motion.external(
    types.serial.motion.at_rest(horizon=horizon)
)
splitter, combiner = arm.split(
    serial.split.at(joint=1, tip_wrench=tip_wrench, mount_motion=mount_motion)
)
first, second = splitter.subchains
first_state, second_state = splitter.states(state)

inputs = combiner.inputs([first_inputs, second_inputs])
tip_wrench.replace(arm.joint_wrenches(inputs, state, joint=1))
mount_motion.replace(arm.motion(inputs, state, link=1))
```

/// backends

::: faran.models.serial.basic.NumPySerialSplitDescription
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialSplitDescription
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

/// backends

::: faran.models.serial.basic.NumPySerialSplitter
    options:
      show_root_heading: true
      heading_level: 3

::: faran.models.serial.accelerated.JaxSerialSplitter
    options:
      show_root_heading: true
      heading_level: 3

///

/// backends

::: faran.models.serial.basic.NumPySerialCombiner
    options:
      show_root_heading: true
      heading_level: 3

::: faran.models.serial.accelerated.JaxSerialCombiner
    options:
      show_root_heading: true
      heading_level: 3

///

\bibliography
