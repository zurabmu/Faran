from typing import NamedTuple

from faran.types import Array

from jaxtyping import Float

type WrenchCoordinates = (
    Float[Array, " T"]
    | Float[Array, " T 1 1"]
    | Float[Array, " M"]
    | Float[Array, " T S M"]
)


class Wrench(NamedTuple):
    force_x: WrenchCoordinates
    force_y: WrenchCoordinates
    moment: WrenchCoordinates


class MotionSubspace(NamedTuple):
    angular: Float[Array, " M"]
    linear_x: Float[Array, " M"]
    linear_y: Float[Array, " M"]


class SpatialInertia(NamedTuple):
    rotational: Float[Array, " M"]
    first_moment_x: Float[Array, " M"]
    first_moment_y: Float[Array, " M"]
    mass: Float[Array, " M"]


class CoordinateBody(NamedTuple):
    subspace: MotionSubspace
    inertia: SpatialInertia


def summed_inertia(first: SpatialInertia, second: SpatialInertia) -> SpatialInertia:
    return SpatialInertia(
        *(
            first_coordinate + second_coordinate
            for first_coordinate, second_coordinate in zip(first, second, strict=True)
        )
    )


def projected(
    left: MotionSubspace, inertia: SpatialInertia, right: MotionSubspace
) -> Float[Array, " M"]:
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
    return Wrench(*(values[time_step, None] for values in wrenches))
