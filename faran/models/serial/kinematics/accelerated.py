from typing import NamedTuple, Sequence

from faran.models.serial.chain import (
    SerialLink,
    SerialPrismaticJoint,
    SerialRevoluteJoint,
)
from faran.models.serial.chain.accelerated import JaxSerialChain, Values
from faran.models.serial.kinematics.common import Frame, MovingBody

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


class DirectedFrame(NamedTuple):
    """A frame with the cosine and sine of its angle."""

    frame: Frame
    cos: Values
    sin: Values


class DirectedLinkFrames(NamedTuple):
    joint: Frame
    """The joint frame, fixed in the parent's link frame at the joint's origin."""

    link: DirectedFrame
    """The link frame, which the joint moves relative to the joint frame."""


def mount_and_link_frames(
    *,
    chain: JaxSerialChain,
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

    return [mount, *(link.link.frame for link in frames)]


def moving_bodies(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
) -> list[MovingBody]:
    zeros = [jnp.zeros_like(position) for position in positions]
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
) -> list[DirectedLinkFrames]:
    parent = directed(mount)
    frames = []

    for link, position, velocity, acceleration in zip(
        links, positions, velocities, accelerations, strict=True
    ):
        joint = placed_at(parent, origin=link.origin)
        frame = DirectedLinkFrames(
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


def placed_at(parent: DirectedFrame, *, origin: tuple[float, float, float]) -> Frame:
    """Returns the frame at the given pose [x, y, angle] in the parent frame."""
    x, y, angle = origin
    offset = offset_by(parent, offset=(x, y))

    return offset._replace(angle=offset.angle + angle)


def moved_by_joint(
    link: SerialLink,
    *,
    joint: Frame,
    position: Values,
    velocity: Values,
    acceleration: Values,
) -> DirectedFrame:
    match link.joint:
        case SerialRevoluteJoint():
            return directed(
                joint._replace(
                    angle=joint.angle + position,
                    angular_velocity=joint.angular_velocity + velocity,
                    angular_acceleration=joint.angular_acceleration + acceleration,
                )
            )
        case SerialPrismaticJoint():
            axis = directed(joint)

            return axis._replace(
                frame=slid_along(
                    axis,
                    distance=position,
                    velocity=velocity,
                    acceleration=acceleration,
                )
            )


def directed(frame: Frame) -> DirectedFrame:
    # NOTE: Without the barrier, XLA copies the trigonometry into every fusion that
    # uses it, which makes it the dominant cost of an evaluation.
    cos, sin = jax.lax.optimization_barrier(
        (jnp.cos(frame.angle), jnp.sin(frame.angle))
    )

    return DirectedFrame(frame=frame, cos=cos, sin=sin)


def offset_by(directed: DirectedFrame, *, offset: tuple[Values, Values]) -> Frame:
    """Returns the frame moved rigidly by an offset [x, y] in its own axes."""
    frame = directed.frame
    x, y = offset
    offset_x = x * directed.cos - y * directed.sin
    offset_y = x * directed.sin + y * directed.cos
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
    directed: DirectedFrame,
    *,
    distance: Values,
    velocity: Values,
    acceleration: Values,
) -> Frame:
    """Returns the frame moved along its x axis by a distance that changes with the
    given rates."""
    cos, sin = directed.cos, directed.sin
    offset = offset_by(directed, offset=(distance, 0.0))
    coriolis = 2.0 * directed.frame.angular_velocity * velocity

    return offset._replace(
        velocity_x=offset.velocity_x + velocity * cos,
        velocity_y=offset.velocity_y + velocity * sin,
        acceleration_x=offset.acceleration_x + acceleration * cos - coriolis * sin,
        acceleration_y=offset.acceleration_y + acceleration * sin + coriolis * cos,
    )


def frame_of_components(components: Float[JaxArray, "... 9 1"]) -> Frame:
    return Frame(*(components[..., index, :] for index in range(len(Frame._fields))))
