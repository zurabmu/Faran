from typing import Any, NamedTuple


class Wrench(NamedTuple):
    force_x: Any
    force_y: Any
    moment: Any


class MotionSubspace(NamedTuple):
    """The planar spatial velocity, at the world origin, that a unit rate of one
    coordinate causes."""

    angular: Any
    linear_x: Any
    linear_y: Any


class SpatialInertia(NamedTuple):
    """Planar spatial inertia about the world origin. Inertias of rigidly connected
    bodies add component-wise."""

    rotational: Any
    """Moment of inertia about the world origin, in kg m²."""

    first_moment_x: Any
    """Mass times the x position of the center of mass, in kg m."""

    first_moment_y: Any
    """Mass times the y position of the center of mass, in kg m."""

    mass: Any
    """In kilograms."""


class CoordinateBody(NamedTuple):
    """A generalized coordinate together with the body it moves directly."""

    subspace: MotionSubspace
    inertia: SpatialInertia


def summed_inertia(first: SpatialInertia, second: SpatialInertia) -> SpatialInertia:
    return SpatialInertia(
        *(
            first_component + second_component
            for first_component, second_component in zip(first, second, strict=True)
        )
    )


def projected(
    left: MotionSubspace, inertia: SpatialInertia, right: MotionSubspace
) -> Any:
    momentum_angular = (
        inertia.rotational * right.angular
        - inertia.first_moment_y * right.linear_x
        + inertia.first_moment_x * right.linear_y
    )
    momentum_x = inertia.mass * right.linear_x - inertia.first_moment_y * right.angular
    momentum_y = inertia.mass * right.linear_y + inertia.first_moment_x * right.angular

    return (
        left.angular * momentum_angular
        + left.linear_x * momentum_x
        + left.linear_y * momentum_y
    )
