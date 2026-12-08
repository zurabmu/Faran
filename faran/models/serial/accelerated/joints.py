from typing import Final, Protocol
from dataclasses import dataclass, replace

from faran.types import PlanarPose, PlanarPoint
from faran.models.serial.accelerated.frames import (
    RolloutValues,
    Frame,
    cos_and_sin,
    slid_along,
)
from faran.models.serial.accelerated.spatial import MotionSubspace, Wrench

import jax.numpy as jnp

NO_LIMITS: Final = (float("-inf"), float("inf"))


class JaxSerialJoint(Protocol):
    @property
    def origin(self) -> PlanarPose:
        """Pose of the link relative to its parent's link frame when the joint position
        is zero."""
        ...

    def relocated(self, origin: PlanarPose) -> "JaxSerialJoint":
        """Returns a copy of the joint at the given origin. Every other property of the
        joint is unchanged."""
        ...

    @property
    def effort_limits(self) -> tuple[float, float]:
        """Lower and upper limit of the joint effort."""
        ...

    def moved(
        self,
        frame: Frame,
        *,
        position: RolloutValues,
        velocity: RolloutValues,
        acceleration: RolloutValues,
    ) -> Frame:
        """Returns the joint frame moved by the joint position, velocity and
        acceleration."""
        ...

    def motion_subspace(self, frame: Frame) -> MotionSubspace:
        """Returns the motion that a unit rate of the joint coordinate causes, given the
        moved frame."""
        ...

    def effort(self, wrench: Wrench, *, frame: Frame) -> RolloutValues:
        """Returns the part of the wrench on the link that acts along the joint, given
        the moved frame."""
        ...


@dataclass(kw_only=True, frozen=True)
class JaxSerialRevoluteJoint(JaxSerialJoint):
    """Turns the link about its origin. The coordinate is the angle from the
    link's pose at joint position zero, counterclockwise, in radians."""

    _origin: PlanarPose
    _effort_limits: tuple[float, float]

    @staticmethod
    def create(
        *,
        origin: PlanarPose = PlanarPose.origin(),
        effort_limits: tuple[float, float] = NO_LIMITS,
    ) -> "JaxSerialRevoluteJoint":
        """Creates a revolute joint.

        Args:
            origin: Pose of the link relative to its parent's link frame when the
                joint position is zero.
            effort_limits: Lower and upper limit of the joint torque, in N m.
        """
        return JaxSerialRevoluteJoint(_origin=origin, _effort_limits=effort_limits)

    @property
    def origin(self) -> PlanarPose:
        return self._origin

    def relocated(self, origin: PlanarPose) -> "JaxSerialRevoluteJoint":
        return replace(self, _origin=origin)

    @property
    def effort_limits(self) -> tuple[float, float]:
        return self._effort_limits

    def moved(
        self,
        frame: Frame,
        *,
        position: RolloutValues,
        velocity: RolloutValues,
        acceleration: RolloutValues,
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

    def effort(self, wrench: Wrench, *, frame: Frame) -> RolloutValues:
        return wrench.moment


@dataclass(kw_only=True, frozen=True)
class JaxSerialPrismaticJoint(JaxSerialJoint):
    """Slides the link along its x axis. The coordinate is the distance from the
    link's pose at joint position zero, in meters."""

    _origin: PlanarPose
    _effort_limits: tuple[float, float]

    @staticmethod
    def create(
        *,
        origin: PlanarPose = PlanarPose.origin(),
        effort_limits: tuple[float, float] = NO_LIMITS,
    ) -> "JaxSerialPrismaticJoint":
        """Creates a prismatic joint.

        Args:
            origin: Pose of the link relative to its parent's link frame when the
                joint position is zero. The link slides along the x axis of the origin.
            effort_limits: Lower and upper limit of the joint force, in N.
        """
        return JaxSerialPrismaticJoint(_origin=origin, _effort_limits=effort_limits)

    @property
    def origin(self) -> PlanarPose:
        return self._origin

    def relocated(self, origin: PlanarPose) -> "JaxSerialPrismaticJoint":
        return replace(self, _origin=origin)

    @property
    def effort_limits(self) -> tuple[float, float]:
        return self._effort_limits

    def moved(
        self,
        frame: Frame,
        *,
        position: RolloutValues,
        velocity: RolloutValues,
        acceleration: RolloutValues,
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

    def effort(self, wrench: Wrench, *, frame: Frame) -> RolloutValues:
        return wrench.force_x * frame.cos + wrench.force_y * frame.sin


@dataclass(kw_only=True, frozen=True)
class JaxSerialLink:
    """A rigid link of a planar serial chain and the joint that attaches the link to
    its parent."""

    joint: JaxSerialJoint
    mass: float
    center_of_mass: PlanarPoint
    inertia: float

    @staticmethod
    def create(
        *,
        joint: JaxSerialJoint,
        mass: float,
        center_of_mass: PlanarPoint = PlanarPoint.origin(),
        inertia: float = 0.0,
    ) -> "JaxSerialLink":
        """Creates a link.

        Args:
            joint: Attaches the link to its parent.
            mass: Mass of the link, in kilograms.
            center_of_mass: Position relative to the link's frame.
            inertia: Moment of inertia about the center of mass, in kg m².
        """
        return JaxSerialLink(
            joint=joint, mass=mass, center_of_mass=center_of_mass, inertia=inertia
        )
