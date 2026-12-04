from faran import PlanarPoint

import numpy as np


def test_that_a_point_made_from_an_array_has_the_coordinates_of_the_array() -> None:
    assert PlanarPoint.of(np.array([1.5, -2.0])) == PlanarPoint.of(x=1.5, y=-2.0)
