from typing import NamedTuple

from jaxtyping import Array as JaxArray, Float


import jax
import jax.numpy as jnp

type Values = JaxArray | float
"""A JAX array of per-rollout values, or a scalar."""


class Frame(NamedTuple):
    x: Float[JaxArray, "..."]
    y: Float[JaxArray, "..."]
    angle: Float[JaxArray, "..."]
    velocity_x: Float[JaxArray, "..."]
    velocity_y: Float[JaxArray, "..."]
    angular_velocity: Float[JaxArray, "..."]
    acceleration_x: Float[JaxArray, "..."]
    acceleration_y: Float[JaxArray, "..."]
    angular_acceleration: Float[JaxArray, "..."]


class LinkFrames(NamedTuple):
    joint: Frame
    """The joint frame, fixed in the parent's link frame at the joint's origin."""

    link: Frame
    """The link frame, which the joint moves relative to the joint frame."""


class MountFrames(NamedTuple):
    """The frame the first joint is mounted on."""

    evaluations: Frame
    """The mount frame at each evaluation of the integration scheme, with arrays of
    shape (T, S, 1)."""

    step_ends: Frame
    """The mount frame after each time step, with arrays of shape (T, 1)."""


class MovingBody(NamedTuple):
    """A rigid body of the chain with the frame at its center of mass."""

    mass: float
    inertia: float
    """Moment of inertia about the center of mass, in kg m²."""

    center: Frame


def in_uniform_field(frame: Frame, *, acceleration: tuple[float, float]) -> Frame:
    """Returns the frame with the effect of a uniform field on its accelerations,
    given the field's acceleration [x, y] in m/s²."""
    field_x, field_y = acceleration

    return frame._replace(
        acceleration_x=frame.acceleration_x - field_x,
        acceleration_y=frame.acceleration_y - field_y,
    )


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


def placed_at(parent: DirectedFrame, *, origin: tuple[float, float, float]) -> Frame:
    x, y, angle = origin
    offset = offset_by(parent, offset=(x, y))

    return offset._replace(angle=offset.angle + angle)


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
