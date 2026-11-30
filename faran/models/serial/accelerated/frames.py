import math
from typing import NamedTuple

from faran.models.serial.common import SerialPose

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp

type Values = JaxArray | float
"""A JAX array of per-rollout values, or a scalar."""


class Frame(NamedTuple):
    """The motion of a frame in the world frame.

    Attributes:
        cos: Cosine of the angle.
        sin: Sine of the angle.
    """

    x: Float[JaxArray, "..."]
    y: Float[JaxArray, "..."]
    angle: Float[JaxArray, "..."]
    velocity_x: Float[JaxArray, "..."]
    velocity_y: Float[JaxArray, "..."]
    angular_velocity: Float[JaxArray, "..."]
    acceleration_x: Float[JaxArray, "..."]
    acceleration_y: Float[JaxArray, "..."]
    angular_acceleration: Float[JaxArray, "..."]
    cos: Float[JaxArray, "..."]
    sin: Float[JaxArray, "..."]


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


def cos_and_sin(
    angle: Float[JaxArray, "..."],
) -> tuple[Float[JaxArray, "..."], Float[JaxArray, "..."]]:
    # NOTE: Without the barrier, XLA copies the trigonometry into every fusion that
    # uses it, which makes the trigonometry the dominant cost of an evaluation.
    return jax.lax.optimization_barrier((jnp.cos(angle), jnp.sin(angle)))


def placed_at(parent: Frame, *, origin: SerialPose) -> Frame:
    x, y, angle = origin
    offset = offset_by(parent, offset=(x, y))
    cos, sin = math.cos(angle), math.sin(angle)

    # NOTE: Angle sum identities, so that no trigonometry is computed per rollout.
    return offset._replace(
        angle=offset.angle + angle,
        cos=offset.cos * cos - offset.sin * sin,
        sin=offset.sin * cos + offset.cos * sin,
    )


def offset_by(frame: Frame, *, offset: tuple[Values, Values]) -> Frame:
    """Returns the frame moved rigidly by an offset [x, y] in its own axes."""
    x, y = offset
    offset_x = x * frame.cos - y * frame.sin
    offset_y = x * frame.sin + y * frame.cos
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
    cos, sin = frame.cos, frame.sin
    offset = offset_by(frame, offset=(distance, 0.0))
    coriolis = 2.0 * frame.angular_velocity * velocity

    return offset._replace(
        velocity_x=offset.velocity_x + velocity * cos,
        velocity_y=offset.velocity_y + velocity * sin,
        acceleration_x=offset.acceleration_x + acceleration * cos - coriolis * sin,
        acceleration_y=offset.acceleration_y + acceleration * sin + coriolis * cos,
    )


def frame_of_components(components: Float[JaxArray, "... 9 1"]) -> Frame:
    (
        x,
        y,
        angle,
        velocity_x,
        velocity_y,
        angular_velocity,
        acceleration_x,
        acceleration_y,
        angular_acceleration,
    ) = (components[..., index, :] for index in range(components.shape[-2]))
    cos, sin = cos_and_sin(angle)

    return Frame(
        x=x,
        y=y,
        angle=angle,
        velocity_x=velocity_x,
        velocity_y=velocity_y,
        angular_velocity=angular_velocity,
        acceleration_x=acceleration_x,
        acceleration_y=acceleration_y,
        angular_acceleration=angular_acceleration,
        cos=cos,
        sin=sin,
    )
