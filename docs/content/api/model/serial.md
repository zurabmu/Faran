---
status: draft
---

# Serial Chain Model

The serial chain model describes a planar chain of rigid links on a mount, such as a robot arm or a pendulum on a cart. Each link is attached to the previous link by a revolute or a prismatic joint, and the control input sets the effort of each joint. The joint accelerations follow from the rigid-body dynamics of the chain[@Featherstone2008], with gravity along $-y$.

/// live | Double pendulum

```python
--8<-- "docs/snippets/serial.py"
```

///

## Chain

The links are numbered from the mount outward. Link 0 is the mount, and link $k$ is the $k$-th link from the mount. Joint $k$ attaches link $k + 1$ to link $k$, so a chain of $n$ links has the joints $0$ to $n - 1$.

Each link has a frame. The origin of joint $k$ is a pose in the frame of link $k$, and the frame of link $k + 1$ is at the joint origin when the joint position is zero. A revolute joint turns the frame of link $k + 1$ about the joint origin by the joint angle, counterclockwise for a positive angle. A prismatic joint slides the frame along the x axis of the joint origin by the joint position. Points on a link, such as the center of mass, are given in the frame of the link.

An arm with two links on a fixed mount is created with:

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
    tip_wrench=serial.tip_wrench.none(),
    gravity=9.81,
    integration_scheme=serial.integration_scheme.semi_implicit_euler(
        time_step_size=0.02, substep_count=2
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
        - split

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
        - split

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

The state $\mathsf{x} = [\mathbf{q}, \dot{\mathbf{q}}]$ holds the position of each joint, followed by the velocity of each joint. A joint position is an angle in radians for a revolute joint and a distance in meters for a prismatic joint. The control input $\mathsf{u} = \boldsymbol{\tau}$ holds the effort of each joint, which is a torque in N m for a revolute joint and a force in N for a prismatic joint.

A [clipped sampler](../sampler/clipped.md) keeps the sampled efforts of a planner within the effort limits of the joints.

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

The joint accelerations $\ddot{\mathbf{q}}$ are the solution of the equation of motion in equation [](#equation-serial-motion).

/// equation | equation-serial-motion

$$
M(\mathbf{q}) \, \ddot{\mathbf{q}} = \boldsymbol{\tau} - \mathbf{b}(\mathbf{q}, \dot{\mathbf{q}})
$$

- $\mathbf{q}$ and $\dot{\mathbf{q}}$ are the joint positions and velocities.
- $\ddot{\mathbf{q}}$ is the vector of joint accelerations.
- $M(\mathbf{q})$ is the joint-space mass matrix. On a fixed mount, the kinetic energy of the chain is $\frac{1}{2} \dot{\mathbf{q}}^\top M(\mathbf{q}) \, \dot{\mathbf{q}}$.
- $\boldsymbol{\tau}$ is the vector of clipped efforts.
- $\mathbf{b}(\mathbf{q}, \dot{\mathbf{q}})$ is the bias effort: the effort at which the joint accelerations are zero. The bias effort includes gravity, the centrifugal and Coriolis effects, the tip wrench and the motion of the mount.

///

The bias effort is computed with the recursive Newton–Euler algorithm at zero joint accelerations[@Featherstone2008]. The motion of each link is computed first, from the mount to the last link. Then the wrench at each joint is computed from the last link to the mount, with equation [](#equation-serial-joint-wrench).

/// equation | equation-serial-joint-wrench

$$
\begin{aligned}
\mathbf{f}_k &= \mathbf{f}_{k+1} - m_{k+1} (\ddot{\mathbf{c}}_{k+1} - \mathbf{g}) \\
n_k &= n_{k+1} + (\mathbf{p}_{k+1} - \mathbf{p}_k) \times \mathbf{f}_{k+1} - I_{k+1} \, \ddot{\theta}_{k+1} - (\mathbf{c}_{k+1} - \mathbf{p}_k) \times m_{k+1} (\ddot{\mathbf{c}}_{k+1} - \mathbf{g})
\end{aligned}
$$

- $\mathbf{f}_k$ and $n_k$ are the force and the moment that link $k + 1$ exerts on link $k$ at joint $k$. The moment is about $\mathbf{p}_k$.
- $\mathbf{p}_k$ is the position of the origin of joint $k$.
- $m_{k+1}$ is the mass of link $k + 1$.
- $I_{k+1}$ is the moment of inertia of link $k + 1$ about the center of mass of the link.
- $\mathbf{c}_{k+1}$ and $\ddot{\mathbf{c}}_{k+1}$ are the position and the acceleration of the center of mass of link $k + 1$.
- $\ddot{\theta}_{k+1}$ is the angular acceleration of link $k + 1$.
- $\mathbf{g} = [0, -g]$ is the gravitational acceleration.
- $\mathbf{f}_n$ and $n_n$ are the force and the moment of the tip wrench, and $\mathbf{p}_n$ is the point where the tip wrench acts.
- $\mathbf{a} \times \mathbf{b} = a_x b_y - a_y b_x$ is the cross product of two planar vectors.

///

All positions and accelerations in equation [](#equation-serial-joint-wrench) are in the world frame. Link $k$ exerts the wrench $(-\mathbf{f}_k, -n_k)$ on link $k + 1$, and the bias effort $b_k$ of joint $k$ is the part of that wrench that acts along the joint. For a revolute joint, $b_k$ is the moment $-n_k$. For a prismatic joint, $b_k$ is the force $-\mathbf{f}_k$ along the x axis of the joint origin.

The mass matrix is computed with the composite rigid body algorithm[@Walker1982], which Featherstone also describes[@Featherstone2008].

### Integration

The semi-implicit Euler scheme integrates the joint accelerations over each time step in substeps of equal size. The method is also called the symplectic Euler method[@Hairer2006]. Each substep updates the joint velocities first, and then the joint positions with the updated velocities, as equation [](#equation-serial-integration) shows. The efforts and the tip wrench stay the same over a time step.

/// equation | equation-serial-integration

$$
\begin{aligned}
\dot{\mathbf{q}}_{s+1} &= \dot{\mathbf{q}}_s + h \, \ddot{\mathbf{q}}_s \\
\mathbf{q}_{s+1} &= \mathbf{q}_s + h \, \dot{\mathbf{q}}_{s+1}
\end{aligned}
$$

- $\mathbf{q}_s$ and $\dot{\mathbf{q}}_s$ are the joint positions and velocities at substep $s$ of a time step.
- $\ddot{\mathbf{q}}_s$ is the solution of equation [](#equation-serial-motion) at $\mathbf{q}_s$ and $\dot{\mathbf{q}}_s$.
- $h = \Delta t / N$ is the substep size, where $\Delta t$ is the time step size and $N$ is the substep count.

///

Smaller substeps reduce the drift of the total energy of the chain over a simulation.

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

## Mount

A fixed mount attaches the chain to the world frame. A moving mount follows the motion that a motion provider returns, such as the motion of a vehicle that carries an arm. The pose and the velocity of a moving mount at each substep are integrated from the accelerations with the integration scheme of the chain.

`serial.provider.external_motion` creates a motion provider whose motion can be replaced between planner steps, for example with a motion that a sensor measures:

```python
from faran.numpy import model, types

serial = model.serial
mount_motion = serial.provider.external_motion(
    types.serial.motion.at_rest(horizon=horizon)
)
mount = serial.mount.moving(motion=mount_motion)

# Before a planner step
mount_motion.replace(measured_motion)
```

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

::: faran.models.serial.basic.NumPySerialExternalMotion
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialExternalMotion
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

## Tip Wrench

The tip wrench is a force and a moment that act on the last link, at a point in the frame of the last link. When the chain and the mount are at rest, the joint efforts balance gravity and the tip wrench, as equation [](#equation-serial-statics) shows[@Lynch2017].

/// equation | equation-serial-statics

$$
\boldsymbol{\tau} = \boldsymbol{\tau}_g(\mathbf{q}) - J(\mathbf{q})^\top \mathbf{F}
$$

- $\boldsymbol{\tau}$ is the vector of efforts that hold the chain at rest.
- $\boldsymbol{\tau}_g(\mathbf{q})$ is the vector of efforts that hold the chain at rest without a tip wrench.
- $J(\mathbf{q})$ is the Jacobian that maps the joint velocities to the velocity $[\dot{x}, \dot{y}, \dot{\theta}]$ of the point where the tip wrench acts.
- $\mathbf{F} = [f_x, f_y, n]$ is the tip wrench, with the moment $n$ about the point where the tip wrench acts.

///

A tip wrench provider returns the wrench for each time step. `serial.provider.external_tip_wrench` creates a provider whose wrench can be replaced between planner steps, like the external motion provider of a [mount](#mount). The tip wrench of a load of 0.5 kg at the end of the second link of the arm is created with:

```python
from faran import PlanarPoint
from faran.numpy import model, types

serial = model.serial
weight = serial.provider.external_tip_wrench(
    types.serial.wrench_sequence.constant(horizon=horizon, force_y=-0.5 * 9.81)
)
tip_wrench = serial.tip_wrench.provided(weight, point=PlanarPoint.of(x=0.4))
```

/// backends

::: faran.models.serial.basic.NumPySerialNoTipWrench
    options:
      show_root_heading: true
      heading_level: 3
      members: []

::: faran.models.serial.accelerated.JaxSerialNoTipWrench
    options:
      show_root_heading: true
      heading_level: 3
      members: []

///

/// backends

::: faran.models.serial.basic.NumPySerialProvidedTipWrench
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.models.serial.accelerated.JaxSerialProvidedTipWrench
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

The model measures the [pose](#faran.models.serial.basic.NumPySerialModel.pose) and the [velocity](#faran.models.serial.basic.NumPySerialModel.velocity) of a point on a link, and the [energy](#faran.models.serial.basic.NumPySerialModel.energy) and the [linear momentum](#faran.models.serial.basic.NumPySerialModel.momentum) of the chain. The energy and the momentum are defined by equation [](#equation-serial-energy).

/// equation | equation-serial-energy

$$
\begin{aligned}
T &= \sum_{k=1}^{n} \tfrac{1}{2} m_k \lVert \dot{\mathbf{c}}_k \rVert^2 + \tfrac{1}{2} I_k \, \dot{\theta}_k^2 \\
V &= \sum_{k=1}^{n} m_k \, g \, c_{k,y} \\
\mathbf{p} &= \sum_{k=1}^{n} m_k \, \dot{\mathbf{c}}_k
\end{aligned}
$$

- $T$ is the kinetic energy, and $V$ is the potential energy.
- $\mathbf{p}$ is the linear momentum.
- $m_k$ is the mass of link $k$.
- $I_k$ is the moment of inertia of link $k$ about the center of mass of the link.
- $\mathbf{c}_k$ and $\dot{\mathbf{c}}_k$ are the position and the velocity of the center of mass of link $k$ in the world frame, and $c_{k,y}$ is the y coordinate of the position.
- $\dot{\theta}_k$ is the angular velocity of link $k$.
- $g$ is the gravitational acceleration.

///

Each quantity can be called with a state batch, and has the methods `sequence` for a state sequence and `state` for a single state:

```python
tip = PlanarPoint.of(x=0.4)
poses = arm.pose(state_batch, link=2, point=tip)
path = arm.pose.sequence(state_sequence, link=2, point=tip)
pose = arm.pose.state(state, link=2, point=tip)
energy = arm.energy.sequence(state_sequence)
```

On a moving mount, the state at time step $t$ of a batch or a sequence is measured with the mount at the end of time step $t$, because `simulate` and `forward` return the state after each time step. A single state is measured with the mount at the end of the first time step.

The [energy](../metrics/index.md#energy) and [momentum](../metrics/index.md#momentum) metrics report the energy and the momentum of the states that a collector collects in a simulation.

`extract.serial.frame` creates an extractor of the pose and the velocity of a point on a link, for the [planar pose tracking cost](../costs/tracking.md#planar-pose-tracking-cost).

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

## Motion and Joint Wrenches

[`motion`](#faran.models.serial.basic.NumPySerialModel.motion) and [`joint_wrenches`](#faran.models.serial.basic.NumPySerialModel.joint_wrenches) simulate the chain over a sequence of inputs, like `forward`. `motion` returns the motion of a link in the form that a [moving mount](#mount) takes. `joint_wrenches` returns $(\mathbf{f}_k, n_k)$ of equation [](#equation-serial-joint-wrench) at joint $k$, in the form that a [tip wrench](#tip-wrench) provider returns. With more than one substep, the accelerations of the motion and the joint wrenches are averaged over the substeps of each time step.

## Split

[`split`](#faran.models.serial.basic.NumPySerialModel.split) splits a chain at some of the joints into subchains, so that a separate planner can control each subchain. Each subchain is a serial chain model. At a split joint $k$, the subchain that ends at the joint carries a tip wrench at the origin of joint $k$, and the subchain that starts at the joint is mounted on link $k$.

The subchains move as the whole chain does if each split joint $k$ gets the tip wrench that `joint_wrenches(joint=k)` of the whole chain returns, and the mount motion that `motion(link=k)` returns. Both methods take the inputs of the whole chain, which the combiner combines from the inputs of the subchains:

```python
from faran.numpy import model, types

serial = model.serial
tip_wrench = serial.provider.external_tip_wrench(
    types.serial.wrench_sequence.constant(horizon=horizon)
)
mount_motion = serial.provider.external_motion(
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

The subchains reproduce the whole chain exactly when the integration scheme has one substep. With more substeps, the subchains approximate the whole chain, since `joint_wrenches` and `motion` average over the substeps.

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
