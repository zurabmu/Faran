from typing import Iterable, Sequence
from itertools import accumulate

from faran.models.serial.chain import (
    SerialLink,
    SerialPrismaticJoint,
    SerialRevoluteJoint,
)
from faran.models.serial.chain.accelerated import JaxSerialChain, Values
from faran.models.serial.kinematics.common import Frame, lifted_by_gravity
from faran.models.serial.kinematics.accelerated import (
    DirectedFrame,
    DirectedLinkFrames,
    link_frames,
    offset_by,
)
from faran.models.serial.dynamics.common import (
    CoordinateBody,
    MotionSubspace,
    SpatialInertia,
    Wrench,
    projected,
    summed_inertia,
)

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


def accelerations_of(
    positions: Float[JaxArray, "D M"],
    velocities: Float[JaxArray, "D M"],
    inputs: Float[JaxArray, "D M"],
    mount: Frame,
    tip: Wrench,
    *,
    chain: JaxSerialChain,
) -> Float[JaxArray, "D M"]:
    frames = frames_of(
        chain=chain,
        mount=mount,
        positions=list(positions),
        velocities=list(velocities),
        accelerations=list(jnp.zeros_like(positions)),
    )
    # NOTE: The barriers stop XLA from recomputing the kinematics inside every fusion
    # that uses the mass matrix or the bias forces, which grows with the link count.
    matrix, wrenches = jax.lax.optimization_barrier(
        (
            mass_matrix(links=chain.links, frames=frames),
            wrenches_of(
                links=chain.links, frames=frames, tip=tip, tip_point=chain.tip_point
            ),
        )
    )
    bias = jnp.stack(efforts_of(links=chain.links, frames=frames, wrenches=wrenches))

    return jnp.stack(cholesky_solved(matrix, list(inputs - bias)))


def frames_of(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
) -> list[DirectedLinkFrames]:
    """Returns the frames of each link, with gravity in their accelerations."""
    return link_frames(
        links=chain.links,
        mount=lifted_by_gravity(mount, gravity=chain.gravity),
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )


def mass_matrix(
    *, links: Sequence[SerialLink], frames: Sequence[DirectedLinkFrames]
) -> list[list[Values]]:
    """Returns the lower triangle, row by row."""
    bodies = coordinate_bodies(links=links, frames=frames)
    composites = list(
        accumulate((body.inertia for body in reversed(bodies)), func=summed_inertia)
    )[::-1]

    return [
        [
            projected(bodies[row].subspace, composites[row], bodies[column].subspace)
            for column in range(row + 1)
        ]
        for row in range(len(bodies))
    ]


def cholesky_solved(
    lower_triangle: Sequence[Sequence[Values]], right: Sequence[Values]
) -> list[Values]:
    """Unrolled over the entries, so every operation is elementwise over rollouts."""
    factor = cholesky_factor(lower_triangle)

    return back_substituted(factor, forward_substituted(factor, right))


def cholesky_factor(
    lower_triangle: Sequence[Sequence[Values]],
) -> list[list[Values]]:
    factor: list[list[Values]] = []

    for row, entries in enumerate(lower_triangle):
        factor.append([])
        for column in range(row + 1):
            remainder = entries[column] - sum_of(
                factor[row][k] * factor[column][k] for k in range(column)
            )
            factor[row].append(
                jnp.sqrt(remainder)
                if row == column
                else remainder / factor[column][column]
            )

    return factor


def forward_substituted(
    factor: Sequence[Sequence[Values]], right: Sequence[Values]
) -> list[Values]:
    solution: list[Values] = []

    for row in range(len(factor)):
        solution.append(
            (right[row] - sum_of(factor[row][k] * solution[k] for k in range(row)))
            / factor[row][row]
        )

    return solution


def back_substituted(
    factor: Sequence[Sequence[Values]], right: Sequence[Values]
) -> list[Values]:
    size = len(factor)
    solution: list[Values] = [jnp.zeros(())] * size

    for row in reversed(range(size)):
        solution[row] = (
            right[row]
            - sum_of(factor[k][row] * solution[k] for k in range(row + 1, size))
        ) / factor[row][row]

    return solution


def sum_of(values: Iterable[Values]) -> Values:
    return sum(values, jnp.zeros(()))


def coordinate_bodies(
    *, links: Sequence[SerialLink], frames: Sequence[DirectedLinkFrames]
) -> list[CoordinateBody]:
    return [
        CoordinateBody(
            subspace=motion_subspace(link, frame=frame.link),
            inertia=link_inertia(link, frame=frame.link),
        )
        for link, frame in zip(links, frames, strict=True)
    ]


def motion_subspace(link: SerialLink, *, frame: DirectedFrame) -> MotionSubspace:
    origin = frame.frame

    match link.joint:
        case SerialRevoluteJoint():
            return MotionSubspace(
                angular=jnp.ones_like(origin.x), linear_x=origin.y, linear_y=-origin.x
            )
        case SerialPrismaticJoint():
            return MotionSubspace(
                angular=jnp.zeros_like(origin.x),
                linear_x=frame.cos + jnp.zeros_like(origin.x),
                linear_y=frame.sin + jnp.zeros_like(origin.x),
            )


def link_inertia(link: SerialLink, *, frame: DirectedFrame) -> SpatialInertia:
    center = offset_by(frame, offset=link.center_of_mass)
    point_mass = point_mass_inertia(mass=link.mass, x=center.x, y=center.y)

    return point_mass._replace(rotational=point_mass.rotational + link.inertia)


def point_mass_inertia(*, mass: float, x: Values, y: Values) -> SpatialInertia:
    return SpatialInertia(
        rotational=mass * (x**2 + y**2),
        first_moment_x=mass * x,
        first_moment_y=mass * y,
        mass=mass + jnp.zeros_like(x),
    )


def efforts_of(
    *,
    links: Sequence[SerialLink],
    frames: Sequence[DirectedLinkFrames],
    wrenches: Sequence[Wrench],
) -> list[Values]:
    """Returns the effort of each joint, given the wrench it exerts on its link."""
    return [
        effort_of(link, frame=frame.link, wrench=wrench)
        for link, frame, wrench in zip(links, frames, wrenches, strict=True)
    ]


def effort_of(link: SerialLink, *, frame: DirectedFrame, wrench: Wrench) -> Values:
    match link.joint:
        case SerialRevoluteJoint():
            return wrench.moment
        case SerialPrismaticJoint():
            return wrench.force_x * frame.cos + wrench.force_y * frame.sin


def joint_wrenches(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
    tip: Wrench,
) -> list[Wrench]:
    frames = frames_of(
        chain=chain,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )

    return wrenches_of(
        links=chain.links, frames=frames, tip=tip, tip_point=chain.tip_point
    )


def wrenches_of(
    *,
    links: Sequence[SerialLink],
    frames: Sequence[DirectedLinkFrames],
    tip: Wrench,
    tip_point: tuple[float, float],
) -> list[Wrench]:
    """Returns the wrench each joint exerts on its link, about the origin of the
    joint frame."""
    wrench_on_child = Wrench(
        force_x=-tip.force_x, force_y=-tip.force_y, moment=-tip.moment
    )
    child = offset_by(frames[-1].link, offset=tip_point)
    wrenches = []

    for link, frame in reversed(list(zip(links, frames, strict=True))):
        wrench_on_child = wrench_on_link(
            link=link, frame=frame, child=child, wrench_on_child=wrench_on_child
        )
        wrenches.append(wrench_on_child)
        child = frame.joint

    return wrenches[::-1]


def wrench_on_link(
    *,
    link: SerialLink,
    frame: DirectedLinkFrames,
    child: Frame,
    wrench_on_child: Wrench,
) -> Wrench:
    """Returns the wrench the joint exerts on the link, given the wrench the link
    exerts on its child about the child's point of attachment."""
    origin = frame.joint
    center = offset_by(frame.link, offset=link.center_of_mass)
    inertial_x = link.mass * center.acceleration_x
    inertial_y = link.mass * center.acceleration_y

    return Wrench(
        force_x=inertial_x + wrench_on_child.force_x,
        force_y=inertial_y + wrench_on_child.force_y,
        moment=link.inertia * frame.link.frame.angular_acceleration
        + wrench_on_child.moment
        + (child.x - origin.x) * wrench_on_child.force_y
        - (child.y - origin.y) * wrench_on_child.force_x
        + (center.x - origin.x) * inertial_y
        - (center.y - origin.y) * inertial_x,
    )
