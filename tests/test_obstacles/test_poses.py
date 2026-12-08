from typing import Sequence

from numtypes import array

import numpy as np

from tests.dsl import mppi as data, backends


class test_that_position_covariance_of_planar_obstacle_poses_holds_the_x_and_y_coordinates:
    @staticmethod
    def cases(data) -> Sequence[tuple]:
        return [
            (
                poses := data.planar_obstacle_poses(
                    x=np.zeros((T := 1, K := 1)),
                    y=np.zeros((T, K)),
                    covariance=array(
                        [
                            [
                                [[1.0], [0.1], [0.2]],
                                [[0.1], [2.0], [0.3]],
                                [[0.2], [0.3], [3.0]],
                            ]
                        ],
                        shape=(T, 3, 3, K),
                    ),
                ),
                expected := array(
                    [[[[1.0], [0.1]], [[0.1], [2.0]]]], shape=(T, 2, 2, K)
                ),
            ),
        ]

    @backends.parametrize(
        ["poses", "expected"],
        numpy=cases(data=data.numpy),
        jax=lambda cases=cases: cases(data=data.jax),
    )
    def test(self, poses, expected) -> None:
        assert np.allclose(poses.position_covariance(), expected)


class test_that_position_covariance_of_planar_obstacle_poses_is_absent_when_the_poses_have_no_covariance:
    @staticmethod
    def cases(data) -> Sequence[tuple]:
        return [
            (
                poses := data.planar_obstacle_poses(
                    x=np.zeros((T := 1, K := 1)), y=np.zeros((T, K))
                ),
            ),
        ]

    @backends.parametrize(
        ["poses"],
        numpy=cases(data=data.numpy),
        jax=lambda cases=cases: cases(data=data.jax),
    )
    def test(self, poses) -> None:
        assert poses.position_covariance() is None
