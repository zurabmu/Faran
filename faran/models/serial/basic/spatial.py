from typing import NamedTuple

from faran.types import Array

from jaxtyping import Float


class Wrench(NamedTuple):
    force_x: Float[Array, "..."]
    force_y: Float[Array, "..."]
    moment: Float[Array, "..."]


class MotionSubspace(NamedTuple):
    """The planar spatial velocity, at the world origin, that a unit rate of one
    coordinate causes."""

    angular: Float[Array, "..."]
    linear_x: Float[Array, "..."]
    linear_y: Float[Array, "..."]


class SpatialInertia(NamedTuple):
    """Planar spatial inertia about the world origin. Inertias of rigidly connected
    bodies add component-wise.

    Attributes:
        rotational: Moment of inertia about the world origin, in kg m².
        first_moment_x: Mass times the x position of the center of mass, in kg m.
        first_moment_y: Mass times the y position of the center of mass, in kg m.
        mass: In kilograms.
    """

    rotational: Float[Array, "..."]
    first_moment_x: Float[Array, "..."]
    first_moment_y: Float[Array, "..."]
    mass: Float[Array, "..."]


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
) -> Float[Array, "..."]:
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


def wrench_at(wrenches: Wrench, *, time_step: int) -> Wrench:
    return Wrench(*(values[time_step] for values in wrenches))
