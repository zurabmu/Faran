from typing import Any, NamedTuple


class Frame(NamedTuple):
    x: Any
    y: Any
    angle: Any
    velocity_x: Any
    velocity_y: Any
    angular_velocity: Any
    acceleration_x: Any
    acceleration_y: Any
    angular_acceleration: Any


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


def lifted_by_gravity(frame: Frame, *, gravity: float) -> Frame:
    # NOTE: Accelerating the mount upward by g is equivalent to gravity acting downward
    # on every link.
    return frame._replace(acceleration_y=frame.acceleration_y + gravity)
