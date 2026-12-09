from dataclasses import dataclass

from faran.types.array import Array, jaxtyped

from numtypes import array
from jaxtyping import Float

import numpy as np

type VerticesArray = Float[Array, "P 2"]


@jaxtyped
@dataclass(frozen=True)
class ConvexPolygon:
    """A convex polygon that approximates the shape of an object for the SAT distance
    extractor."""

    vertices: VerticesArray
    """The (x, y) coordinates of the vertices in the frame of the object, in
    counterclockwise order. Every edge must have a positive length."""

    def __post_init__(self) -> None:
        verify_positive_edge_lengths(self.vertices)

    @staticmethod
    def square(*, size: float = 1.0) -> "ConvexPolygon":
        """Creates a square centered at the origin.

        Args:
            size: The length of each side of the square.
        """
        return ConvexPolygon(
            array(
                [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
                shape=(4, 2),
            )
            * size
        )

    @staticmethod
    def rectangle(*, length: float = 1.0, width: float = 1.0) -> "ConvexPolygon":
        """Creates a rectangle centered at the origin.

        Args:
            length: The length of the rectangle along the x-axis.
            width: The width of the rectangle along the y-axis.
        """
        half_length = length / 2
        half_width = width / 2
        return ConvexPolygon(
            array(
                [
                    [-half_length, -half_width],
                    [half_length, -half_width],
                    [half_length, half_width],
                    [-half_length, half_width],
                ],
                shape=(4, 2),
            )
        )


def verify_positive_edge_lengths(vertices: VerticesArray) -> None:
    edges = np.roll(vertices, -1, axis=0) - vertices
    edge_lengths = np.linalg.norm(edges, axis=-1)

    assert np.all(edge_lengths > 1e-10), (
        f"Polygon edges must have non-zero length. Got lengths: {edge_lengths}"
    )
