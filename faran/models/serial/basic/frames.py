from typing import NamedTuple

from faran.types import Array
from faran.models.serial.common import SerialPose

from jaxtyping import Float

import numpy as np

type Values = Array | float
"""A NumPy array of per-rollout values, or a scalar."""


class Frame(NamedTuple):
    x: Float[Array, "..."]
    y: Float[Array, "..."]
    angle: Float[Array, "..."]
    velocity_x: Float[Array, "..."]
    velocity_y: Float[Array, "..."]
    angular_velocity: Float[Array, "..."]
    acceleration_x: Float[Array, "..."]
    acceleration_y: Float[Array, "..."]
    angular_acceleration: Float[Array, "..."]


class LinkFrames(NamedTuple):
    """The frames of a link and of the joint that moves the link.

    Attributes:
        joint: The joint frame, fixed in the parent's link frame at the joint's origin.
        link: The link frame, which the joint moves relative to the joint frame.
    """

    joint: Frame
    link: Frame


class MountFrames(NamedTuple):
    """The frame the first joint is mounted on.

    Attributes:
        evaluations: The mount frame at each evaluation of the integration scheme, with
            arrays of shape (T, S, 1).
        step_ends: The mount frame after each time step, with arrays of shape (T, 1).
    """

    evaluations: Frame
    step_ends: Frame


class MovingBody(NamedTuple):
    """A rigid body of the chain, with a frame at the center of mass of the body.

    Attributes:
        inertia: Moment of inertia about the center of mass, in kg m².
    """

    mass: float
    inertia: float
    center: Frame


def in_uniform_field(frame: Frame, *, acceleration: tuple[float, float]) -> Frame:
    """Returns the frame with the accelerations changed by a uniform field, given the
    acceleration [x, y] of the field in m/s²."""
    field_x, field_y = acceleration

    return frame._replace(
        acceleration_x=frame.acceleration_x - field_x,
        acceleration_y=frame.acceleration_y - field_y,
    )


def placed_at(frame: Frame, *, origin: SerialPose) -> Frame:
    x, y, angle = origin
    offset = offset_by(frame, offset=(x, y))

    return offset._replace(angle=offset.angle + angle)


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
