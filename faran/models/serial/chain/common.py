from typing import Any, Final
from dataclasses import dataclass

NO_LIMITS: Final = (float("-inf"), float("inf"))


@dataclass(frozen=True)
class SerialRevoluteJoint:
    """Turns the link about its origin. The coordinate is the angle from the
    link's pose at joint position zero, counterclockwise, in radians."""


@dataclass(frozen=True)
class SerialPrismaticJoint:
    """Slides the link along its x axis. The coordinate is the distance from the
    link's pose at joint position zero, in meters."""


type SerialJoint = SerialRevoluteJoint | SerialPrismaticJoint


@dataclass(kw_only=True, frozen=True)
class SerialLink:
    """A rigid link of a planar serial chain and the joint that attaches it to its
    parent."""

    joint: SerialJoint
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
    ) -> "SerialLink":
        """Creates a link attached by a revolute joint.

        Args:
            origin: Pose [x, y, angle] of the link at joint position zero, relative to
                its parent, in meters and radians.
            mass: In kilograms.
            center_of_mass: Position [x, y] relative to the link, in meters.
            inertia: Moment of inertia about the center of mass, in kg m².
            effort_limits: Lower and upper limit of the joint torque, in N m.
        """
        return SerialLink(
            joint=SerialRevoluteJoint(),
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
    ) -> "SerialLink":
        """Creates a link attached by a prismatic joint, such as a cart on a rail.

        Args:
            mass: In kilograms.
            origin: Pose [x, y, angle] of the link at joint position zero, relative to
                its parent, in meters and radians.
            center_of_mass: Position [x, y] relative to the link, in meters.
            inertia: Moment of inertia about the center of mass, in kg m².
            effort_limits: Lower and upper limit of the joint force, in N.
        """
        return SerialLink(
            joint=SerialPrismaticJoint(),
            origin=origin,
            mass=mass,
            center_of_mass=center_of_mass,
            inertia=inertia,
            effort_limits=effort_limits,
        )


def assert_same_shapes(*, first: Any, second: Any, name: str) -> None:
    assert first.shape == second.shape, (
        f"The {name} must have matching shapes. Found {first.shape} and {second.shape}."
    )


def assert_coordinate_count(*, expected: int, found: int, name: str) -> None:
    assert expected == found, (
        f"The {name} must have one value per joint of the chain. Expected {expected}, "
        f"found {found}."
    )


def assert_is_link(*, link_count: int, link: int) -> None:
    assert 0 <= link <= link_count, (
        f"The link must be the mount or one of the chain's links. Expected 0 to "
        f"{link_count}, found {link}."
    )


def assert_is_joint(*, link_count: int, joint: int) -> None:
    assert 0 <= joint < link_count, (
        f"The joint must be one of the chain's joints. Expected 0 to "
        f"{link_count - 1}, found {joint}."
    )


def assert_covers_horizon(*, name: str, length: int, horizon: int) -> None:
    assert length >= horizon, (
        f"The {name} must cover the simulated horizon. Expected at least {horizon} "
        f"time steps, found {length}."
    )
