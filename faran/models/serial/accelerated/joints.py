from typing import Protocol
from dataclasses import dataclass

from faran.models.serial.accelerated.frames import (
    Values,
    Frame,
    cos_and_sin,
    slid_along,
)
from faran.models.serial.accelerated.spatial import MotionSubspace, Wrench
from faran.models.serial.common import NO_LIMITS

import jax.numpy as jnp


class JaxSerialJoint(Protocol):
    def moved(
        self, frame: Frame, *, position: Values, velocity: Values, acceleration: Values
    ) -> Frame:
        """Returns the joint frame moved by the joint coordinate and its rates."""
        ...

    def motion_subspace(self, frame: Frame) -> MotionSubspace:
        """Returns the motion that a unit rate of the joint coordinate causes, given the
        moved frame."""
        ...

    def effort(self, wrench: Wrench, *, frame: Frame) -> Values:
        """Returns the part of the wrench on the link that acts along the joint, given
        the moved frame."""
        ...


@dataclass(frozen=True)
class JaxSerialRevoluteJoint(JaxSerialJoint):
    """Turns the link about its origin. The coordinate is the angle from the
    link's pose at joint position zero, counterclockwise, in radians."""

    def moved(
        self, frame: Frame, *, position: Values, velocity: Values, acceleration: Values
    ) -> Frame:
        angle = frame.angle + position
        cos, sin = cos_and_sin(angle)

        return frame._replace(
            angle=angle,
            cos=cos,
            sin=sin,
            angular_velocity=frame.angular_velocity + velocity,
            angular_acceleration=frame.angular_acceleration + acceleration,
        )

    def motion_subspace(self, frame: Frame) -> MotionSubspace:
        return MotionSubspace(
            angular=jnp.ones_like(frame.x), linear_x=frame.y, linear_y=-frame.x
        )

    def effort(self, wrench: Wrench, *, frame: Frame) -> Values:
        return wrench.moment


@dataclass(frozen=True)
class JaxSerialPrismaticJoint(JaxSerialJoint):
    """Slides the link along its x axis. The coordinate is the distance from the
    link's pose at joint position zero, in meters."""

    def moved(
        self, frame: Frame, *, position: Values, velocity: Values, acceleration: Values
    ) -> Frame:
        return slid_along(
            frame, distance=position, velocity=velocity, acceleration=acceleration
        )

    def motion_subspace(self, frame: Frame) -> MotionSubspace:
        return MotionSubspace(
            angular=jnp.zeros_like(frame.x),
            linear_x=frame.cos + jnp.zeros_like(frame.x),
            linear_y=frame.sin + jnp.zeros_like(frame.x),
        )

    def effort(self, wrench: Wrench, *, frame: Frame) -> Values:
        return wrench.force_x * frame.cos + wrench.force_y * frame.sin


@dataclass(kw_only=True, frozen=True)
class JaxSerialLink:
    """A rigid link of a planar serial chain and the joint that attaches it to its
    parent."""

    joint: JaxSerialJoint
    origin: tuple[float, float, float]
    mass: float
    center_of_mass: tuple[float, float]
    inertia: float
    effort_limits: tuple[float, float]

    @staticmethod
    def revolute(
        *,
        origin: tuple[float, float, float],
        mass: float,
        center_of_mass: tuple[float, float],
        inertia: float,
        effort_limits: tuple[float, float] = NO_LIMITS,
    ) -> "JaxSerialLink":
        """Creates a link attached by a revolute joint.

        Args:
            origin: Pose [x, y, angle] of the link at joint position zero, relative to
                its parent, in meters and radians.
            mass: In kilograms.
            center_of_mass: Position [x, y] relative to the link, in meters.
            inertia: Moment of inertia about the center of mass, in kg m².
            effort_limits: Lower and upper limit of the joint torque, in N m.
        """
        return JaxSerialLink(
            joint=JaxSerialRevoluteJoint(),
            origin=origin,
            mass=mass,
            center_of_mass=center_of_mass,
            inertia=inertia,
            effort_limits=effort_limits,
        )

    @staticmethod
    def prismatic(
        *,
        mass: float,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        center_of_mass: tuple[float, float] = (0.0, 0.0),
        inertia: float = 0.0,
        effort_limits: tuple[float, float] = NO_LIMITS,
    ) -> "JaxSerialLink":
        """Creates a link attached by a prismatic joint, such as a cart on a rail.

        Args:
            mass: In kilograms.
            origin: Pose [x, y, angle] of the link at joint position zero, relative to
                its parent, in meters and radians.
            center_of_mass: Position [x, y] relative to the link, in meters.
            inertia: Moment of inertia about the center of mass, in kg m².
            effort_limits: Lower and upper limit of the joint force, in N.
        """
        return JaxSerialLink(
            joint=JaxSerialPrismaticJoint(),
            origin=origin,
            mass=mass,
            center_of_mass=center_of_mass,
            inertia=inertia,
            effort_limits=effort_limits,
        )
