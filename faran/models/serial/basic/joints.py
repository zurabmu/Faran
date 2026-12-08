from typing import Final, Protocol
from dataclasses import dataclass, replace

from faran.types import PlanarPose, PlanarPoint
from faran.models.serial.basic.frames import RolloutValues, Frame, slid_along
from faran.models.serial.basic.spatial import MotionSubspace, Wrench

import numpy as np

NO_LIMITS: Final = (float("-inf"), float("inf"))


class NumPySerialJoint(Protocol):
    @property
    def origin(self) -> PlanarPose:
        """Pose of the link relative to its parent's link frame when the joint position
        is zero."""
        ...

    def relocated(self, origin: PlanarPose) -> "NumPySerialJoint":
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
class NumPySerialRevoluteJoint(NumPySerialJoint):
    """Turns the link about its origin. The coordinate is the angle from the
    link's pose at joint position zero, counterclockwise, in radians."""

    _origin: PlanarPose
    _effort_limits: tuple[float, float]

    @staticmethod
    def create(
        *,
        origin: PlanarPose = PlanarPose.origin(),
        effort_limits: tuple[float, float] = NO_LIMITS,
    ) -> "NumPySerialRevoluteJoint":
        """Creates a revolute joint.

        Args:
            origin: Pose of the link relative to its parent's link frame when the
                joint position is zero.
            effort_limits: Lower and upper limit of the joint torque, in N m.
        """
        return NumPySerialRevoluteJoint(_origin=origin, _effort_limits=effort_limits)

    @property
    def origin(self) -> PlanarPose:
        return self._origin

    def relocated(self, origin: PlanarPose) -> "NumPySerialRevoluteJoint":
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
        return frame._replace(
            angle=frame.angle + position,
            angular_velocity=frame.angular_velocity + velocity,
            angular_acceleration=frame.angular_acceleration + acceleration,
        )

    def motion_subspace(self, frame: Frame) -> MotionSubspace:
        return MotionSubspace(
            angular=np.ones_like(frame.x), linear_x=frame.y, linear_y=-frame.x
        )

    def effort(self, wrench: Wrench, *, frame: Frame) -> RolloutValues:
        return wrench.moment


@dataclass(kw_only=True, frozen=True)
class NumPySerialPrismaticJoint(NumPySerialJoint):
    """Slides the link along its x axis. The coordinate is the distance from the
    link's pose at joint position zero, in meters."""

    _origin: PlanarPose
    _effort_limits: tuple[float, float]

    @staticmethod
    def create(
        *,
        origin: PlanarPose = PlanarPose.origin(),
        effort_limits: tuple[float, float] = NO_LIMITS,
    ) -> "NumPySerialPrismaticJoint":
        """Creates a prismatic joint.

        Args:
            origin: Pose of the link relative to its parent's link frame when the
                joint position is zero. The link slides along the x axis of the origin.
            effort_limits: Lower and upper limit of the joint force, in N.
        """
        return NumPySerialPrismaticJoint(_origin=origin, _effort_limits=effort_limits)

    @property
    def origin(self) -> PlanarPose:
        return self._origin

    def relocated(self, origin: PlanarPose) -> "NumPySerialPrismaticJoint":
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
            angular=np.zeros_like(frame.x),
            linear_x=np.cos(frame.angle) + np.zeros_like(frame.x),
            linear_y=np.sin(frame.angle) + np.zeros_like(frame.x),
        )

    def effort(self, wrench: Wrench, *, frame: Frame) -> RolloutValues:
        return wrench.force_x * np.cos(frame.angle) + wrench.force_y * np.sin(
            frame.angle
        )


@dataclass(kw_only=True, frozen=True)
class NumPySerialLink:
    """A rigid link of a planar serial chain and the joint that attaches the link to
    its parent."""

    joint: NumPySerialJoint
    mass: float
    center_of_mass: PlanarPoint
    inertia: float

    @staticmethod
    def create(
        *,
        joint: NumPySerialJoint,
        mass: float,
        center_of_mass: PlanarPoint = PlanarPoint.origin(),
        inertia: float = 0.0,
    ) -> "NumPySerialLink":
        """Creates a link.

        Args:
            joint: Attaches the link to its parent.
            mass: Mass of the link, in kilograms.
            center_of_mass: Position relative to the link's frame.
            inertia: Moment of inertia about the center of mass, in kg m².
        """
        return NumPySerialLink(
            joint=joint, mass=mass, center_of_mass=center_of_mass, inertia=inertia
        )
