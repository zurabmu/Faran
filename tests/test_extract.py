from typing import Sequence

from faran import extract, types, model as create_model, NumPyGaussianBelief

from numtypes import array

import numpy as np

from tests.dsl import mppi as data, backends, probe
from needy import needs

with needs.modules(probe.jax):
    from faran import JaxGaussianBelief


class test_that_positions_of_planar_states_are_extracted:
    @staticmethod
    def cases(extract, types) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.positions(),
                states := types.bicycle.state_batch.of_states(
                    [
                        types.bicycle.state.create(
                            x=(x_1 := 1.0), y=(y_1 := 2.0), heading=0.5, speed=3.0
                        ),
                        types.bicycle.state.create(
                            x=(x_2 := 4.0), y=(y_2 := 5.0), heading=0.6, speed=3.0
                        ),
                    ]
                ),
                expected := array(
                    [[[x_1], [y_1]], [[x_2], [y_2]]], shape=(T := 2, 2, M := 1)
                ),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, types=types.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, types=types.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(extractor(states), expected)


class test_that_headings_of_planar_states_are_extracted:
    @staticmethod
    def cases(extract, types) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.headings(),
                states := types.bicycle.state_batch.of_states(
                    [
                        types.bicycle.state.create(
                            x=1.0, y=2.0, heading=(theta_1 := 0.5), speed=3.0
                        ),
                        types.bicycle.state.create(
                            x=4.0, y=5.0, heading=(theta_2 := 0.6), speed=3.0
                        ),
                    ]
                ),
                expected := array([[theta_1], [theta_2]], shape=(T := 2, M := 1)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, types=types.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, types=types.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(extractor(states), expected)


class test_that_positions_of_observed_planar_obstacles_are_extracted:
    @staticmethod
    def cases(extract, data) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.obstacle_positions(),
                states := data.planar_obstacle_poses(
                    x=array([[x_1 := 1.0, x_2 := 3.0]], shape=(T := 1, K := 2)),
                    y=array([[y_1 := 2.0, y_2 := 4.0]], shape=(T, K)),
                    heading=array([[0.0, 0.1]], shape=(T, K)),
                ),
                expected := array([[[x_1, x_2], [y_1, y_2]]], shape=(T, 2, K)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, data=data.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(extractor.of_states(states), expected)


class test_that_positions_of_sampled_planar_obstacles_are_extracted:
    @staticmethod
    def cases(extract, data) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.sampled_obstacle_positions(),
                states := data.planar_obstacle_pose_samples(
                    x=array([[[x_1 := 1.0]]], shape=(T := 1, K := 1, N := 1)),
                    y=array([[[y_1 := 2.0]]], shape=(T, K, N)),
                    heading=array([[[0.3]]], shape=(T, K, N)),
                ),
                expected := array([[[[x_1]], [[y_1]]]], shape=(T, 2, K, N)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, data=data.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(extractor(states), expected)


class test_that_headings_of_sampled_planar_obstacles_are_extracted:
    @staticmethod
    def cases(extract, data) -> Sequence[tuple]:
        return [
            (
                extractor := extract.planar.sampled_obstacle_headings(),
                states := data.planar_obstacle_pose_samples(
                    x=array([[[1.0]]], shape=(T := 1, K := 1, N := 1)),
                    y=array([[[2.0]]], shape=(T, K, N)),
                    heading=array([[[theta_1 := 0.3]]], shape=(T, K, N)),
                ),
                expected := array([[[theta_1]]], shape=(T, K, N)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, data=data.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, data=data.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(extractor(states), expected)


class test_that_poses_of_predicted_bicycle_obstacles_are_extracted:
    @staticmethod
    def cases(create_model, types, belief) -> Sequence[tuple]:
        return [
            (
                creator := create_model.bicycle.obstacle_prediction(),
                states := types.bicycle.obstacle_state_sequences.create(
                    [
                        belief(
                            mean=array(
                                [
                                    [x := 1.0],
                                    [y := 2.0],
                                    [heading := 0.5],
                                    [3.0],
                                    [0.1],
                                    [0.2],
                                ],
                                shape=(D_x := 6, K := 1),
                            ),
                            covariance=np.zeros((D_x, D_x, K)),
                        )
                    ]
                ),
                expected := array([[[x], [y], [heading]]], shape=(T := 1, 3, K)),
            ),
        ]

    @backends.parametrize(
        ["creator", "states", "expected"],
        numpy=cases(
            create_model=create_model.numpy,
            types=types.numpy,
            belief=NumPyGaussianBelief,
        ),
        jax=lambda cases=cases: cases(
            create_model=create_model.jax,
            types=types.jax,
            belief=JaxGaussianBelief,
        ),
    )
    def test(self, creator, states, expected) -> None:
        assert np.allclose(creator(states=states), expected)


class test_that_bicycle_obstacle_prediction_is_empty_when_no_obstacle_was_observed:
    @staticmethod
    def cases(create_model) -> Sequence[tuple]:
        return [
            (
                creator := create_model.bicycle.obstacle_prediction(),
                horizon := 5,
            ),
        ]

    @backends.parametrize(
        ["creator", "horizon"],
        numpy=cases(create_model=create_model.numpy),
        jax=lambda cases=cases: cases(create_model=create_model.jax),
    )
    def test(self, creator, horizon) -> None:
        prediction = creator.empty(horizon=horizon)

        assert prediction.horizon == horizon
        assert prediction.count == 0


class test_that_poses_of_predicted_unicycle_obstacles_are_extracted:
    @staticmethod
    def cases(create_model, types, belief) -> Sequence[tuple]:
        return [
            (
                creator := create_model.unicycle.obstacle_prediction(),
                states := types.unicycle.obstacle_state_sequences.create(
                    [
                        belief(
                            mean=array(
                                [
                                    [x := 1.0],
                                    [y := 2.0],
                                    [heading := 0.5],
                                    [3.0],
                                    [0.1],
                                ],
                                shape=(D_x := 5, K := 1),
                            ),
                            covariance=np.zeros((D_x, D_x, K)),
                        )
                    ]
                ),
                expected := array([[[x], [y], [heading]]], shape=(T := 1, 3, K)),
            ),
        ]

    @backends.parametrize(
        ["creator", "states", "expected"],
        numpy=cases(
            create_model=create_model.numpy,
            types=types.numpy,
            belief=NumPyGaussianBelief,
        ),
        jax=lambda cases=cases: cases(
            create_model=create_model.jax,
            types=types.jax,
            belief=JaxGaussianBelief,
        ),
    )
    def test(self, creator, states, expected) -> None:
        assert np.allclose(creator(states=states), expected)


class test_that_unicycle_obstacle_prediction_is_empty_when_no_obstacle_was_observed:
    @staticmethod
    def cases(create_model) -> Sequence[tuple]:
        return [
            (
                creator := create_model.unicycle.obstacle_prediction(),
                horizon := 5,
            ),
        ]

    @backends.parametrize(
        ["creator", "horizon"],
        numpy=cases(create_model=create_model.numpy),
        jax=lambda cases=cases: cases(create_model=create_model.jax),
    )
    def test(self, creator, horizon) -> None:
        prediction = creator.empty(horizon=horizon)

        assert prediction.horizon == horizon
        assert prediction.count == 0


class test_that_path_parameters_of_mpcc_states_are_extracted:
    @staticmethod
    def cases(extract, types) -> Sequence[tuple]:
        return [
            (
                extractor := extract.mpcc.path_parameters(),
                states := types.augmented.state_batch.of(
                    physical=types.bicycle.state_batch.of_states(
                        [
                            types.bicycle.state.create(
                                x=1.0, y=2.0, heading=0.5, speed=3.0
                            ),
                            types.bicycle.state.create(
                                x=4.0, y=5.0, heading=0.6, speed=3.0
                            ),
                        ]
                    ),
                    virtual=types.simple.state_batch.of_states(
                        [
                            types.simple.state.create(np.array([s_1 := 0.5])),
                            types.simple.state.create(np.array([s_2 := 1.5])),
                        ]
                    ),
                ),
                expected := array([[s_1], [s_2]], shape=(T := 2, M := 1)),
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, types=types.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, types=types.jax),
    )
    def test(self, extractor, states, expected) -> None:
        assert np.allclose(extractor(states), expected)


class test_that_path_parameters_of_an_mpcc_state_sequence_are_extracted_for_each_step:
    @staticmethod
    def cases(extract, types) -> Sequence[tuple]:
        return [
            (
                extractor := extract.mpcc.path_parameters(),
                states := types.augmented.state_sequence.of(
                    physical=types.bicycle.state_sequence.of_states(
                        [
                            types.bicycle.state.create(
                                x=1.0, y=2.0, heading=0.5, speed=3.0
                            ),
                            types.bicycle.state.create(
                                x=4.0, y=5.0, heading=0.6, speed=3.0
                            ),
                        ]
                    ),
                    virtual=types.simple.state_sequence.of_states(
                        [
                            types.simple.state.create(np.array([s_1 := 0.5])),
                            types.simple.state.create(np.array([s_2 := 1.5])),
                        ]
                    ),
                ),
                expected := [s_1, s_2],
            ),
        ]

    @backends.parametrize(
        ["extractor", "states", "expected"],
        numpy=cases(extract=extract.numpy, types=types.numpy),
        jax=lambda cases=cases: cases(extract=extract.jax, types=types.jax),
    )
    def test(self, extractor, states, expected) -> None:
        path_parameters = extractor.of_sequence(states)

        assert [
            path_parameters.step(index) for index in range(path_parameters.horizon)
        ] == expected
