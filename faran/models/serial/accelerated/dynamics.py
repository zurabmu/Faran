from typing import Iterable, Sequence
from itertools import accumulate

from faran.types import PlanarPoint
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import (
    RolloutValues,
    Frame,
    in_uniform_field,
    LinkFrames,
    offset_by,
)
from faran.models.serial.accelerated.joints import JaxSerialLink
from faran.models.serial.accelerated.kinematics import link_frames
from faran.models.serial.accelerated.spatial import (
    CoordinateBody,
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
    frames = link_frames(
        links=chain.links,
        mount=in_uniform_field(mount, acceleration=chain.gravity_vector),
        positions=list(positions),
        velocities=list(velocities),
        accelerations=list(jnp.zeros_like(positions)),
    )
    # NOTE: Without the barriers, XLA recomputes the kinematics inside every fusion
    # that uses the mass matrix or the bias forces, and the cost of the recomputation
    # grows with the link count.
    matrix, wrenches = jax.lax.optimization_barrier(
        (
            mass_matrix_lower_triangle(links=chain.links, frames=frames),
            wrenches_of(
                links=chain.links, frames=frames, tip=tip, tip_point=chain.tip_point
            ),
        )
    )
    bias = jnp.stack(efforts_of(links=chain.links, frames=frames, wrenches=wrenches))

    return jnp.stack(cholesky_solved(matrix, list(inputs - bias)))


def mass_matrix_lower_triangle(
    *, links: Sequence[JaxSerialLink], frames: Sequence[LinkFrames]
) -> list[list[RolloutValues]]:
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
    lower_triangle: Sequence[Sequence[RolloutValues]], right: Sequence[RolloutValues]
) -> list[RolloutValues]:
    # NOTE: The solution is unrolled over the matrix entries, so that every operation
    # is elementwise over the rollouts.
    factor = cholesky_factor(lower_triangle)

    return back_substituted(factor, forward_substituted(factor, right))


def cholesky_factor(
    lower_triangle: Sequence[Sequence[RolloutValues]],
) -> list[list[RolloutValues]]:
    factor: list[list[RolloutValues]] = []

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
    factor: Sequence[Sequence[RolloutValues]], right: Sequence[RolloutValues]
) -> list[RolloutValues]:
    solution: list[RolloutValues] = []

    for row in range(len(factor)):
        solution.append(
            (right[row] - sum_of(factor[row][k] * solution[k] for k in range(row)))
            / factor[row][row]
        )

    return solution


def back_substituted(
    factor: Sequence[Sequence[RolloutValues]], right: Sequence[RolloutValues]
) -> list[RolloutValues]:
    size = len(factor)
    solution: list[RolloutValues] = [jnp.zeros(())] * size

    for row in reversed(range(size)):
        solution[row] = (
            right[row]
            - sum_of(factor[k][row] * solution[k] for k in range(row + 1, size))
        ) / factor[row][row]

    return solution


def sum_of(values: Iterable[RolloutValues]) -> RolloutValues:
    return sum(values, jnp.zeros(()))


def coordinate_bodies(
    *, links: Sequence[JaxSerialLink], frames: Sequence[LinkFrames]
) -> list[CoordinateBody]:
    return [
        CoordinateBody(
            subspace=link.joint.motion_subspace(frame.link),
            inertia=link_inertia(link, frame=frame.link),
        )
        for link, frame in zip(links, frames, strict=True)
    ]


def link_inertia(link: JaxSerialLink, *, frame: Frame) -> SpatialInertia:
    center = offset_by(frame, offset=link.center_of_mass)
    point_mass = point_mass_inertia(mass=link.mass, x=center.x, y=center.y)

    return point_mass._replace(rotational=point_mass.rotational + link.inertia)


def point_mass_inertia(
    *, mass: float, x: Float[JaxArray, " M"], y: Float[JaxArray, " M"]
) -> SpatialInertia:
    return SpatialInertia(
        rotational=mass * (x**2 + y**2),
        first_moment_x=mass * x,
        first_moment_y=mass * y,
        mass=mass + jnp.zeros_like(x),
    )


def efforts_of(
    *,
    links: Sequence[JaxSerialLink],
    frames: Sequence[LinkFrames],
    wrenches: Sequence[Wrench],
) -> list[RolloutValues]:
    return [
        link.joint.effort(wrench, frame=frame.link)
        for link, frame, wrench in zip(links, frames, wrenches, strict=True)
    ]


def joint_wrenches(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
    accelerations: Sequence[RolloutValues],
    tip: Wrench,
) -> list[Wrench]:
    frames = link_frames(
        links=chain.links,
        mount=in_uniform_field(mount, acceleration=chain.gravity_vector),
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )

    return wrenches_of(
        links=chain.links, frames=frames, tip=tip, tip_point=chain.tip_point
    )


def equilibrium_efforts(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    tip: Wrench,
) -> list[RolloutValues]:
    rest = [jnp.zeros_like(position) for position in positions]
    frames = link_frames(
        links=chain.links,
        mount=in_uniform_field(mount, acceleration=chain.gravity_vector),
        positions=positions,
        velocities=rest,
        accelerations=rest,
    )

    return efforts_of(
        links=chain.links,
        frames=frames,
        wrenches=wrenches_of(
            links=chain.links, frames=frames, tip=tip, tip_point=chain.tip_point
        ),
    )


def wrenches_of(
    *,
    links: Sequence[JaxSerialLink],
    frames: Sequence[LinkFrames],
    tip: Wrench,
    tip_point: PlanarPoint,
) -> list[Wrench]:
    wrench_on_next_link = Wrench(
        force_x=-tip.force_x, force_y=-tip.force_y, moment=-tip.moment
    )
    next_origin = offset_by(frames[-1].link, offset=tip_point)
    wrenches = []

    for link, frame in reversed(list(zip(links, frames, strict=True))):
        wrench_on_next_link = wrench_on_link(
            link=link,
            frame=frame,
            next_origin=next_origin,
            wrench_on_next_link=wrench_on_next_link,
        )
        wrenches.append(wrench_on_next_link)
        next_origin = frame.joint

    return wrenches[::-1]


def wrench_on_link(
    *,
    link: JaxSerialLink,
    frame: LinkFrames,
    next_origin: Frame,
    wrench_on_next_link: Wrench,
) -> Wrench:
    origin = frame.joint
    center = offset_by(frame.link, offset=link.center_of_mass)
    inertial_x = link.mass * center.acceleration_x
    inertial_y = link.mass * center.acceleration_y

    return Wrench(
        force_x=inertial_x + wrench_on_next_link.force_x,
        force_y=inertial_y + wrench_on_next_link.force_y,
        moment=link.inertia * frame.link.angular_acceleration
        + wrench_on_next_link.moment
        + (next_origin.x - origin.x) * wrench_on_next_link.force_y
        - (next_origin.y - origin.y) * wrench_on_next_link.force_x
        + (center.x - origin.x) * inertial_y
        - (center.y - origin.y) * inertial_x,
    )
