from typing import NamedTuple

from jaxtyping import Array as JaxArray, Float


class Wrench(NamedTuple):
    force_x: Float[JaxArray, "..."]
    force_y: Float[JaxArray, "..."]
    moment: Float[JaxArray, "..."]


class MotionSubspace(NamedTuple):
    angular: Float[JaxArray, "..."]
    linear_x: Float[JaxArray, "..."]
    linear_y: Float[JaxArray, "..."]


class SpatialInertia(NamedTuple):
    rotational: Float[JaxArray, "..."]
    first_moment_x: Float[JaxArray, "..."]
    first_moment_y: Float[JaxArray, "..."]
    mass: Float[JaxArray, "..."]


class CoordinateBody(NamedTuple):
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
) -> Float[JaxArray, "..."]:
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
