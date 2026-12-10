from typing import Sequence
from itertools import accumulate

from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import (
    RolloutValues,
    Frame,
    LinkFrames,
    in_uniform_field,
    offset_by,
)
from faran.models.serial.basic.joints import NumPySerialLink
from faran.models.serial.basic.kinematics import link_frames
from faran.models.serial.basic.spatial import (
    CoordinateBody,
    SpatialInertia,
    Wrench,
    projected,
    summed_inertia,
)
from faran.types import Array, PlanarPoint

from jaxtyping import Float

import numpy as np


def accelerations_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Float[Array, "D M"],
    velocities: Float[Array, "D M"],
    inputs: Float[Array, "D M"],
    tip: Wrench,
) -> Float[Array, "D M"]:
    zeros = [np.zeros_like(position) for position in positions]
    frames = link_frames(
        links=chain.links,
        mount=in_uniform_field(mount, acceleration=chain.gravity_vector),
        positions=list(positions),
        velocities=list(velocities),
        accelerations=zeros,
    )
    bias = efforts_of(
        links=chain.links,
        frames=frames,
        wrenches=wrenches_of(
            links=chain.links, frames=frames, tip=tip, tip_point=chain.tip_point
        ),
    )
    right_hand_sides = (inputs - np.stack(bias)).T[..., None]

    return np.linalg.solve(
        mass_matrices(links=chain.links, frames=frames), right_hand_sides
    )[..., 0].T


def mass_matrices(
    *, links: Sequence[NumPySerialLink], frames: Sequence[LinkFrames]
) -> Float[Array, "M D D"]:
    bodies = coordinate_bodies(links=links, frames=frames)
    composites = list(
        accumulate((body.inertia for body in reversed(bodies)), func=summed_inertia)
    )[::-1]
    coordinate_count = len(bodies)
    entries = [
        [
            projected(
                bodies[row].subspace,
                composites[max(row, column)],
                bodies[column].subspace,
            )
            for column in range(coordinate_count)
        ]
        for row in range(coordinate_count)
    ]

    return np.moveaxis(np.array(entries), -1, 0)


def coordinate_bodies(
    *, links: Sequence[NumPySerialLink], frames: Sequence[LinkFrames]
) -> list[CoordinateBody]:
    return [
        CoordinateBody(
            subspace=link.joint.motion_subspace(frame.link),
            inertia=link_inertia(link, frame=frame.link),
        )
        for link, frame in zip(links, frames, strict=True)
    ]


def link_inertia(link: NumPySerialLink, *, frame: Frame) -> SpatialInertia:
    center = offset_by(frame, offset=link.center_of_mass)
    point_mass = point_mass_inertia(mass=link.mass, x=center.x, y=center.y)

    return point_mass._replace(rotational=point_mass.rotational + link.inertia)


def point_mass_inertia(
    *, mass: float, x: Float[Array, " M"], y: Float[Array, " M"]
) -> SpatialInertia:
    return SpatialInertia(
        rotational=mass * (x**2 + y**2),
        first_moment_x=mass * x,
        first_moment_y=mass * y,
        mass=mass + np.zeros_like(x),
    )


def efforts_of(
    *,
    links: Sequence[NumPySerialLink],
    frames: Sequence[LinkFrames],
    wrenches: Sequence[Wrench],
) -> list[RolloutValues]:
    return [
        link.joint.effort(wrench, frame=frame.link)
        for link, frame, wrench in zip(links, frames, wrenches, strict=True)
    ]


def joint_wrenches(
    *,
    chain: NumPySerialChain,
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
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    tip: Wrench,
) -> list[RolloutValues]:
    rest = [np.zeros_like(position) for position in positions]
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
    links: Sequence[NumPySerialLink],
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
    link: NumPySerialLink,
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
