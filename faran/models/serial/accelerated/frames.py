import math
from typing import NamedTuple

from faran.types import PlanarPose

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp

type RolloutValues = (
    Float[JaxArray, " M"] | Float[JaxArray, " T M"] | Float[JaxArray, " T S M"]
)


class Frame(NamedTuple):
    x: RolloutValues
    y: RolloutValues
    angle: RolloutValues
    velocity_x: RolloutValues
    velocity_y: RolloutValues
    angular_velocity: RolloutValues
    acceleration_x: RolloutValues
    acceleration_y: RolloutValues
    angular_acceleration: RolloutValues
    cos: RolloutValues
    sin: RolloutValues


class LinkFrames(NamedTuple):
    joint: Frame
    link: Frame


class MountFrames(NamedTuple):
    evaluations: Frame
    step_ends: Frame


class MovingBody(NamedTuple):
    mass: float
    inertia: float
    center: Frame


def in_uniform_field(frame: Frame, *, acceleration: tuple[float, float]) -> Frame:
    field_x, field_y = acceleration

    return frame._replace(
        acceleration_x=frame.acceleration_x - field_x,
        acceleration_y=frame.acceleration_y - field_y,
    )


def cos_and_sin(
    angle: RolloutValues,
) -> tuple[RolloutValues, RolloutValues]:
    # NOTE: Without the barrier, XLA copies the trigonometry into every fusion that
    # uses the cosine or the sine, and the trigonometry becomes the dominant cost of an
    # evaluation.
    return jax.lax.optimization_barrier((jnp.cos(angle), jnp.sin(angle)))


def placed_at(frame: Frame, *, origin: PlanarPose) -> Frame:
    x, y, angle = origin
    offset = offset_by(frame, offset=(x, y))
    cos, sin = math.cos(angle), math.sin(angle)

    # NOTE: The angle sum identities avoid computing trigonometry per rollout.
    return offset._replace(
        angle=offset.angle + angle,
        cos=offset.cos * cos - offset.sin * sin,
        sin=offset.sin * cos + offset.cos * sin,
    )


def offset_by(
    frame: Frame, *, offset: tuple[RolloutValues | float, RolloutValues | float]
) -> Frame:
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
    frame: Frame,
    *,
    distance: RolloutValues,
    velocity: RolloutValues,
    acceleration: RolloutValues,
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


def frame_of_coordinates(
    coordinates: Float[JaxArray, " T 9 1"] | Float[JaxArray, " T S 9 1"],
) -> Frame:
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
    ) = (coordinates[..., index, :] for index in range(coordinates.shape[-2]))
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
