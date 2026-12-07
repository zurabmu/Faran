from typing import NamedTuple

from jaxtyping import Array as JaxArray, Float

type WrenchCoordinates = (
    Float[JaxArray, ""]
    | Float[JaxArray, " T"]
    | Float[JaxArray, " T 1 1"]
    | Float[JaxArray, " M"]
    | Float[JaxArray, " T S M"]
)


class Wrench(NamedTuple):
    force_x: WrenchCoordinates
    force_y: WrenchCoordinates
    moment: WrenchCoordinates


class MotionSubspace(NamedTuple):
    angular: Float[JaxArray, " M"]
    linear_x: Float[JaxArray, " M"]
    linear_y: Float[JaxArray, " M"]


class SpatialInertia(NamedTuple):
    rotational: Float[JaxArray, " M"]
    first_moment_x: Float[JaxArray, " M"]
    first_moment_y: Float[JaxArray, " M"]
    mass: Float[JaxArray, " M"]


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
) -> Float[JaxArray, " M"]:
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
