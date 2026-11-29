from typing import Sequence
from itertools import accumulate

from faran.types import Array
from faran.models.serial.chain import (
    SerialLink,
    SerialPrismaticJoint,
    SerialRevoluteJoint,
)
from faran.models.serial.chain.basic import NumPySerialChain, Values
from faran.models.serial.kinematics.common import (
    Frame,
    LinkFrames,
    lifted_by_gravity,
)
from faran.models.serial.kinematics.basic import link_frames, offset_by
from faran.models.serial.dynamics.common import (
    CoordinateBody,
    MotionSubspace,
    SpatialInertia,
    Wrench,
    projected,
    summed_inertia,
)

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
    frames = frames_of(
        chain=chain,
        mount=mount,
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


def frames_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
) -> list[LinkFrames]:
    """Returns the frames of each link, with gravity in their accelerations."""
    return link_frames(
        links=chain.links,
        mount=lifted_by_gravity(mount, gravity=chain.gravity),
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )


def mass_matrices(
    *, links: Sequence[SerialLink], frames: Sequence[LinkFrames]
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
    *, links: Sequence[SerialLink], frames: Sequence[LinkFrames]
) -> list[CoordinateBody]:
    return [
        CoordinateBody(
            subspace=motion_subspace(link, frame=frame.link),
            inertia=link_inertia(link, frame=frame.link),
        )
        for link, frame in zip(links, frames, strict=True)
    ]


def motion_subspace(link: SerialLink, *, frame: Frame) -> MotionSubspace:
    match link.joint:
        case SerialRevoluteJoint():
            return MotionSubspace(
                angular=np.ones_like(frame.x), linear_x=frame.y, linear_y=-frame.x
            )
        case SerialPrismaticJoint():
            return MotionSubspace(
                angular=np.zeros_like(frame.x),
                linear_x=np.cos(frame.angle) + np.zeros_like(frame.x),
                linear_y=np.sin(frame.angle) + np.zeros_like(frame.x),
            )


def link_inertia(link: SerialLink, *, frame: Frame) -> SpatialInertia:
    center = offset_by(frame, offset=link.center_of_mass)
    point_mass = point_mass_inertia(mass=link.mass, x=center.x, y=center.y)

    return point_mass._replace(rotational=point_mass.rotational + link.inertia)


def point_mass_inertia(*, mass: float, x: Values, y: Values) -> SpatialInertia:
    return SpatialInertia(
        rotational=mass * (x**2 + y**2),
        first_moment_x=mass * x,
        first_moment_y=mass * y,
        mass=mass + np.zeros_like(x),
    )


def efforts_of(
    *,
    links: Sequence[SerialLink],
    frames: Sequence[LinkFrames],
    wrenches: Sequence[Wrench],
) -> list[Values]:
    """Returns the effort of each joint, given the wrench it exerts on its link."""
    return [
        effort_of(link, frame=frame.link, wrench=wrench)
        for link, frame, wrench in zip(links, frames, wrenches, strict=True)
    ]


def effort_of(link: SerialLink, *, frame: Frame, wrench: Wrench) -> Values:
    match link.joint:
        case SerialRevoluteJoint():
            return wrench.moment
        case SerialPrismaticJoint():
            return wrench.force_x * np.cos(frame.angle) + wrench.force_y * np.sin(
                frame.angle
            )


def joint_wrenches(
    *,
    chain: NumPySerialChain,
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
    frames: Sequence[LinkFrames],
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
    *, link: SerialLink, frame: LinkFrames, child: Frame, wrench_on_child: Wrench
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
        moment=link.inertia * frame.link.angular_acceleration
        + wrench_on_child.moment
        + (child.x - origin.x) * wrench_on_child.force_y
        - (child.y - origin.y) * wrench_on_child.force_x
        + (center.x - origin.x) * inertial_y
        - (center.y - origin.y) * inertial_x,
    )


def wrench_at(wrenches: Wrench, *, time_step: int) -> Wrench:
    return Wrench(*(values[time_step] for values in wrenches))
