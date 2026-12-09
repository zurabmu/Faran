from dataclasses import dataclass

from faran.types.array import Array, jaxtyped

from jaxtyping import Float

type OriginsArray = Float[Array, "V 2"]
type RadiiArray = Float[Array, " V"]


@jaxtyped
@dataclass(frozen=True)
class Circles:
    """Circles that approximate the parts of an object."""

    origins: OriginsArray
    """The (x, y) offset of the center of each circle from the position of the object,
    in the frame of the object."""

    radii: RadiiArray
    """The radius of each circle."""
