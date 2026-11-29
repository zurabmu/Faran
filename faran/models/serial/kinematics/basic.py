from typing import Sequence

from faran.types import Array
from faran.models.serial.chain import (
    SerialLink,
    SerialPrismaticJoint,
    SerialRevoluteJoint,
)
from faran.models.serial.chain.basic import NumPySerialChain, Values
from faran.models.serial.kinematics.common import Frame, LinkFrames, MovingBody

from jaxtyping import Float

import numpy as np


def mount_and_link_frames(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
) -> list[Frame]:
    frames = link_frames(
        links=chain.links,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )

    return [mount, *(link.link for link in frames)]


def moving_bodies(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
) -> list[MovingBody]:
    zeros = [np.zeros_like(position) for position in positions]
    frames = link_frames(
        links=chain.links,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=zeros,
    )

    return [
        MovingBody(
            mass=link.mass,
            inertia=link.inertia,
            center=offset_by(frame.link, offset=link.center_of_mass),
        )
        for link, frame in zip(chain.links, frames, strict=True)
    ]


def link_frames(
    *,
    links: Sequence[SerialLink],
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
) -> list[LinkFrames]:
    parent = mount
    frames = []

    for link, position, velocity, acceleration in zip(
        links, positions, velocities, accelerations, strict=True
    ):
        joint = placed_at(parent, origin=link.origin)
        frame = LinkFrames(
            joint=joint,
            link=moved_by_joint(
                link,
                joint=joint,
                position=position,
                velocity=velocity,
                acceleration=acceleration,
            ),
        )
        frames.append(frame)
        parent = frame.link

    return frames


def placed_at(frame: Frame, *, origin: tuple[float, float, float]) -> Frame:
    """Returns the frame at the given pose [x, y, angle] in the frame."""
    x, y, angle = origin
    offset = offset_by(frame, offset=(x, y))

    return offset._replace(angle=offset.angle + angle)


def moved_by_joint(
    link: SerialLink,
    *,
    joint: Frame,
    position: Values,
    velocity: Values,
    acceleration: Values,
) -> Frame:
    match link.joint:
        case SerialRevoluteJoint():
            return joint._replace(
                angle=joint.angle + position,
                angular_velocity=joint.angular_velocity + velocity,
                angular_acceleration=joint.angular_acceleration + acceleration,
            )
        case SerialPrismaticJoint():
            return slid_along(
                joint, distance=position, velocity=velocity, acceleration=acceleration
            )


def offset_by(frame: Frame, *, offset: tuple[Values, Values]) -> Frame:
    """Returns the frame moved rigidly by an offset [x, y] in its own axes."""
    x, y = offset
    cos, sin = np.cos(frame.angle), np.sin(frame.angle)
    offset_x = x * cos - y * sin
    offset_y = x * sin + y * cos
    angular_velocity_squared = frame.angular_velocity**2

    return frame._replace(
        x=frame.x + offset_x,
        y=frame.y + offset_y,
        velocity_x=frame.velocity_x - frame.angular_velocity * offset_y,
        velocity_y=frame.velocity_y + frame.angular_velocity * offset_x,
        acceleration_x=frame.acceleration_x
        - frame.angular_acceleration * offset_y
        - angular_velocity_squared * offset_x,
        acceleration_y=frame.acceleration_y
        + frame.angular_acceleration * offset_x
        - angular_velocity_squared * offset_y,
    )


def slid_along(
    frame: Frame, *, distance: Values, velocity: Values, acceleration: Values
) -> Frame:
    """Returns the frame moved along its x axis by a distance that changes with the
    given rates."""
    cos, sin = np.cos(frame.angle), np.sin(frame.angle)
    offset = offset_by(frame, offset=(distance, 0.0))
    coriolis = 2.0 * frame.angular_velocity * velocity

    return offset._replace(
        velocity_x=offset.velocity_x + velocity * cos,
        velocity_y=offset.velocity_y + velocity * sin,
        acceleration_x=offset.acceleration_x + acceleration * cos - coriolis * sin,
        acceleration_y=offset.acceleration_y + acceleration * sin + coriolis * cos,
    )


def frame_at(frames: Frame, *, time_step: int, evaluation: int) -> Frame:
    return Frame(*(values[time_step, evaluation] for values in frames))


def frame_of_components(components: Float[Array, "... 9 1"]) -> Frame:
    return Frame(*(components[..., index, :] for index in range(len(Frame._fields))))
