from typing import Sequence

from faran import extract, types

from numtypes import array

import numpy as np

from tests.dsl import mppi as data
from tests.dsl import backends


class test_that_positions_of_planar_states_are_extracted:
    @staticmethod
    def cases(extract, types) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.positions(),
                states := types.bicycle.state_batch.of_states(
                    [
                        types.bicycle.state.create(
                            x=1.0, y=2.0, heading=0.5, speed=3.0
                        ),
                        types.bicycle.state.create(
                            x=4.0, y=5.0, heading=0.6, speed=3.0
                        ),
                    ]
                ),
                expected := array([[[1.0], [2.0]], [[4.0], [5.0]]], shape=(2, 2, 1)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, types=types.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, types=types.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(np.asarray(extractor(states)), expected)


class test_that_headings_of_planar_states_are_extracted:
    @staticmethod
    def cases(extract, types) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.headings(),
                states := types.bicycle.state_batch.of_states(
                    [
                        types.bicycle.state.create(
                            x=1.0, y=2.0, heading=0.5, speed=3.0
                        ),
                        types.bicycle.state.create(
                            x=4.0, y=5.0, heading=0.6, speed=3.0
                        ),
                    ]
                ),
                expected := array([[0.5], [0.6]], shape=(2, 1)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, types=types.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, types=types.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(np.asarray(extractor(states)), expected)


class test_that_positions_of_observed_planar_obstacles_are_extracted:
    @staticmethod
    def cases(extract, data) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.obstacle_positions(),
                states := data.planar_obstacle_poses(
                    x=array([[1.0, 3.0]], shape=(T := 1, K := 2)),
                    y=array([[2.0, 4.0]], shape=(T, K)),
                    heading=array([[0.0, 0.1]], shape=(T, K)),
                ),
                expected := array([[[1.0, 3.0], [2.0, 4.0]]], shape=(T, 2, K)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, data=data.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(np.asarray(extractor.of_states(states)), expected)


class test_that_positions_of_sampled_planar_obstacles_are_extracted:
    @staticmethod
    def cases(extract, data) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.sampled_obstacle_positions(),
                states := data.planar_obstacle_pose_samples(
                    x=array([[[1.0]]], shape=(T := 1, K := 1, N := 1)),
                    y=array([[[2.0]]], shape=(T, K, N)),
                    heading=array([[[0.3]]], shape=(T, K, N)),
                ),
                expected := array([[[[1.0]], [[2.0]]]], shape=(T, 2, K, N)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, data=data.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(np.asarray(extractor(states)), expected)


class test_that_headings_of_sampled_planar_obstacles_are_extracted:
    @staticmethod
    def cases(extract, data) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.sampled_obstacle_headings(),
                states := data.planar_obstacle_pose_samples(
                    x=array([[[1.0]]], shape=(T := 1, K := 1, N := 1)),
                    y=array([[[2.0]]], shape=(T, K, N)),
                    heading=array([[[0.3]]], shape=(T, K, N)),
                ),
                expected := array([[[0.3]]], shape=(T, K, N)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, data=data.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(np.asarray(extractor(states)), expected)


class test_that_obstacle_prediction_is_empty_when_no_obstacle_was_observed:
    @staticmethod
    def cases(extract) -> Sequence[tuple]:
        return [
            (
                creator := extract.planar.obstacle_prediction(),
                horizon := 5,
            ),
        ]

    @backends.parametrize(
        ["creator", "horizon"],
        numpy=cases(extract=extract.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax),
    )
    def test(self, creator, horizon) -> None:
        prediction = creator.empty(horizon=horizon)

        assert prediction.horizon == horizon
        assert prediction.count == 0
