from tests.dsl import measure

from pytest import approx

import numpy as np


def test_that_measure_extent_returns_the_width_and_height_of_a_strip() -> None:
    strip = [[1.0, 1.0], [4.0, 3.0], [2.0, 5.0]]

    assert measure.extent(strip) == approx((3.0, 4.0))


def test_that_measure_extent_along_measures_a_strip_along_the_direction() -> None:
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

    assert measure.extent_along(square, direction=(1.0, 1.0)) == approx(np.sqrt(2.0))


def test_that_measure_extent_along_does_not_depend_on_the_length_of_the_direction() -> (
    None
):
    strip = [[0.0, 0.0], [3.0, 4.0]]

    assert measure.extent_along(strip, direction=(6.0, 8.0)) == approx(
        measure.extent_along(strip, direction=(0.6, 0.8))
    )


def test_that_measure_center_returns_the_center_of_the_box_around_a_strip() -> None:
    strip = [[1.0, 1.0], [4.0, 3.0], [2.0, 5.0]]

    assert measure.center(strip) == approx((2.5, 3.0))
